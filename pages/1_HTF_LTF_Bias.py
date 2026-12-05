"""Streamlit page: HTF Sweep/Rejection + LTF BOS Bias (port of the Pine v6 indicator)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # import modules from repo root

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit.components.v1 import html as st_html

import bias_engine as be
import ui
import vela_data as vd
from strategy import drop_forming, period_end
from ui import BG, COL, GRID

st.set_page_config(page_title="HTF Bias", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)

TFS = ["30m", "2h", "4h", "1d"]
TZS = ["Asia/Kolkata", "Asia/Dubai", "America/New_York", "UTC", "Europe/London", "Asia/Tokyo"]
MARKETS = ["twelve:EUR/USD", "twelve:GBP/USD", "twelve:NZD/USD", "PAXGUSDT", "BTCUSDT", "ETHUSDT", "Custom…"]
BOXC = {"ASIA": "#787b86", "LONDON": "#2962ff", "NEW YORK": "#089981"}
DOTC = {"wick_hi": "#ff9800", "wick_lo": "#2962ff", "body_hi": "#9c27b0", "body_lo": "#089981"}


def _ago(a: pd.Timestamp, b: pd.Timestamp) -> str:
    s = max(int((a - b).total_seconds()), 0)
    d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    return f"{d}d {h}h ago" if d else f"{h}h {m}m ago" if h else f"{m}m ago"


def rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


@st.cache_data(ttl=120, show_spinner=False)
def load(sym: str, tf: str, n: int) -> pd.DataFrame:
    return vd.get_bars(sym, tf, n)


@st.cache_data(ttl=900, show_spinner=False)
def load_htf(sym: str, tf: str, n: int) -> pd.DataFrame:
    return vd.get_bars(sym, tf, n)


try:
    vd.configure(oanda_token=st.secrets.get("OANDA_TOKEN"), oanda_env=st.secrets.get("OANDA_ENV"),
                 twelve_key=st.secrets.get("TWELVE_KEY"))
except Exception:
    pass

st.markdown('<div class="brand">HTF BIAS<span>Sweep / Rejection · LTF BOS · Session CISD</span></div>', unsafe_allow_html=True)
c_sym, c_tf, c_btn = st.columns([1.5, 3.6, 0.7], vertical_alignment="bottom")
with c_sym:
    preset = st.selectbox("Market", MARKETS, label_visibility="collapsed")
    symbol = st.text_input("Custom symbol", "coinbase:BTC-USD", label_visibility="collapsed") if preset == "Custom…" else preset
with c_tf:
    interval = st.segmented_control("Timeframe", TFS, default="30m", label_visibility="collapsed") or "30m"
with c_btn:
    if st.button("↻ Refresh", width="stretch"):
        st.cache_data.clear()

with st.sidebar:
    st.header("Chart")
    n_bars = st.slider("Bars to load (chart TF)", 500, 5000, 2000, 250)
    view_bars = st.slider("Bars shown", 60, 1000, 300, 20)
    st.header("Pivots / scan")
    left = st.number_input("Pivot left bars", 1, 20, 1)
    right = st.number_input("Pivot right bars", 1, 20, 1)
    scan = st.number_input("Scan last N chart bars", 1, 500, 30,
                           help="Same as Pine: HTF signals / dots / A-V lines only inside the last N bars.")
    st.header("Show")
    show_labels = st.checkbox("Labels", True)
    show_lines = st.checkbox("HTF A/V lines", True)
    show_bos = st.checkbox("BOS line", True)
    show_inv = st.checkbox("Invalidation line", True)
    show_wick = st.checkbox("High/low dots", True)
    show_body = st.checkbox("Body A/V dots", True)
    show_entry = st.checkbox("Entry sweeps (H4 / H2)", True)
    st.header("7H session entry (30m)")
    show_sess = st.checkbox("Session sweep + CISD entries", True)
    show_box = st.checkbox("Session boxes", True)
    bias_src = st.selectbox("Bias for entry filter", ["Weekly / Daily", "Daily / H4"])
    ny_clock = st.checkbox("Follow New York clock", False)
    lon_only = st.checkbox("New York checks London only", True)
    max_cisd = st.slider("Max candles after sweep for CISD", 1, 20, 6)
    req_body = st.checkbox("CISD candle body at least 40%", True)
    sl_buf = st.number_input("SL buffer (price)", 0.0, 1000.0, 0.0, format="%.5f")
    show_tp = st.checkbox("Show target", False)
    rr = st.number_input("Target (x SL distance)", 0.5, 20.0, 2.0, 0.5)
    tz = st.selectbox("Display timezone", TZS, index=0)

P = be.Params(left=int(left), right=int(right), scan_bars=int(scan), show_labels=show_labels, show_lines=show_lines,
              show_bos=show_bos, show_inv=show_inv, show_wick=show_wick, show_body=show_body, show_entry=show_entry,
              show_sess=show_sess, show_box=show_box, use_wd=bias_src == "Weekly / Daily", ny_clock=ny_clock,
              lon_only=lon_only, max_cisd=int(max_cisd), req_body=req_body, sl_buf=float(sl_buf), show_tp=show_tp,
              rr=float(rr), tz=tz)

try:
    with st.spinner("Loading candles…"):
        raw = load(symbol, interval, n_bars)
        frames_raw = {"4h": ("4h", 1500), "1d": ("1d", 1500), "1w": ("1w", 600)}
        frames = {k: (raw if tf == interval else load_htf(symbol, tf, lim)) for k, (tf, lim) in frames_raw.items()}
except vd.DataError as e:
    st.error(str(e))
    st.stop()

now = pd.Timestamp.now(tz="UTC")
chart = drop_forming(raw, interval, now)                       # engine works on closed bars only (Pine isconfirmed)
frames = {k: drop_forming(v, {"4h": "4h", "1d": "1d", "1w": "1w"}[k], now) for k, v in frames.items()}
if interval == "4h":
    frames["4h"] = chart
if interval == "1d":
    frames["1d"] = chart
if len(chart) < 100 or min(len(v) for v in frames.values()) < 10:
    st.warning("Not enough candles returned.")
    st.stop()

R = be.run(chart, interval, frames, P)
T, N = R.T, len(R.T)
lo_i = max(0, N - view_bars)
step = be.STEP[interval]


def tx(i):
    return T[i] if i < N else T[-1] + step * (i - N + 1)


vb = chart.iloc[lo_i:]
has_vol = float(vb["volume"].sum()) > 0
fig = make_subplots(rows=2 if has_vol else 1, cols=1, shared_xaxes=True, vertical_spacing=0.015,
                    row_heights=[0.8, 0.2] if has_vol else [1.0])
fig.add_trace(go.Candlestick(
    x=T[lo_i:], open=vb["open"], high=vb["high"], low=vb["low"], close=vb["close"],
    increasing_line_color=COL["bull"], increasing_fillcolor=COL["bull"],
    decreasing_line_color=COL["bear"], decreasing_fillcolor=COL["bear"], showlegend=False), row=1, col=1)
if has_vol:
    fig.add_trace(go.Bar(x=T[lo_i:], y=vb["volume"], showlegend=False, hoverinfo="skip",
                         marker_color=[rgba(COL["bull"] if c >= o else COL["bear"], 0.55)
                                       for o, c in zip(vb["open"], vb["close"])]), row=2, col=1)
t_lo = T[lo_i]
shapes, notes = [], []
for b in R.boxes:
    if b["end"] < lo_i:
        continue
    c = BOXC[b["name"]]
    x0 = T[max(b["start"], lo_i)]
    shapes.append(dict(type="rect", x0=x0, x1=tx(b["end"] + 1), y0=b["low"], y1=b["high"], xref="x", yref="y",
                       fillcolor=rgba(c, 0.10), line=dict(color=rgba(c, 0.5), width=1), layer="below"))
    notes.append(dict(x=tx((max(b["start"], lo_i) + b["end"]) // 2), y=b["high"], text=b["name"], showarrow=False,
                      yshift=10, font=dict(color=c, size=10)))
for ln in R.lines:
    if ln["x1"] < t_lo:
        continue
    shapes.append(dict(type="line", x0=max(ln["x0"], t_lo), x1=ln["x1"], y0=ln["y"], y1=ln["y"], xref="x", yref="y",
                       line=dict(color=ln["color"], width=ln["width"], dash=ln["dash"])))
for lb in R.labels:
    if lb["x"] < t_lo:
        continue
    up = lb.get("up")
    notes.append(dict(x=lb["x"], y=lb["y"], text=lb["text"], showarrow=False,
                      yshift=0 if up is None else (-16 if up else 16) * (1 + lb["text"].count("<br>") * 0.9),
                      xanchor="left" if lb.get("left") else "center",
                      font=dict(color=lb["color"], size=lb["size"]), bgcolor=lb["bg"], borderpad=2))
for kind in DOTC:
    pts = [d for d in R.dots if d["kind"] == kind and d["i"] >= lo_i]
    if pts:
        hollow = kind.startswith("body")
        fig.add_trace(go.Scatter(x=[T[d["i"]] for d in pts], y=[d["y"] for d in pts], mode="markers", showlegend=False,
                                 hoverinfo="skip",
                                 marker=dict(size=7 if hollow else 8, color=DOTC[kind], symbol="circle-open" if hollow else "circle",
                                             line=dict(width=1.5, color=DOTC[kind]))), row=1, col=1)
for key, col in (("A", COL["bear"]), ("V", COL["bull"])):
    if key in R.levels:
        fig.add_trace(go.Scatter(x=T[lo_i:], y=R.levels[key][lo_i:], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color=rgba(col, 0.6), width=1.5)), row=1, col=1)

last, last_o = float(chart["close"].iloc[-1]), float(chart["open"].iloc[-1])
lc = COL["bull"] if last >= last_o else COL["bear"]
shapes.append(dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=last, y1=last, line=dict(color=lc, width=1, dash="dot")))
notes.append(dict(xref="paper", x=1, y=last, yref="y", text=f"<b>{ui.pf(last)}</b>", showarrow=False, xanchor="left",
                  font=dict(color="#ffffff", size=11), bgcolor=lc, borderpad=3))
hi_, lo_ = float(vb["high"].max()), float(vb["low"].min())
pad = (hi_ - lo_) * 0.08
fig.update_layout(template="plotly_dark", height=780 if has_vol else 700, margin=dict(l=4, r=78, t=6, b=6),
                  shapes=shapes, annotations=notes, showlegend=False, dragmode="pan", hovermode="x",
                  paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color="#b2b5be", size=11), xaxis_rangeslider_visible=False)
fig.update_xaxes(range=[t_lo, tx(N + 6)], showgrid=True, gridcolor=GRID, zeroline=False, showspikes=True,
                 spikemode="across", spikecolor="#758696", spikethickness=1, spikedash="dot",
                 rangebreaks=ui.gap_breaks(T, step, lo_i))
fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, side="right", showspikes=True, spikemode="across",
                 spikecolor="#758696", spikethickness=1, spikedash="dot")
fig.update_yaxes(range=[lo_ - pad, hi_ + pad], row=1, col=1)

# ---------------------------------------------------------------- dashboard above the chart
cards = "".join(
    f'<div class="card"><div class="lbl">{ui.esc(k)}</div><div class="val" style="color:{COL[c]}">{ui.esc(v)}</div></div>'
    for k, v, c in R.table)
st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)
if R.entries:
    e = R.entries[-1]
    ago = _ago(now, T[e["i"]] + step)
    col = COL["bull"] if "BUY" in e["kind"] else COL["bear"]
    st.markdown(f'<div class="grid3"><div class="card live"><div class="lbl">Latest entry signal</div>'
                f'<div class="val" style="color:{col}">{ui.esc(e["kind"])} · {(T[e["i"]] + step).tz_convert(tz):%d %b %H:%M}</div>'
                f'<div class="sub">{ui.esc(e["text"])} · {ago}</div></div></div>', unsafe_allow_html=True)
close_ms = int(period_end(raw.index[-1], interval).timestamp() * 1000)
st_html(ui.legend_countdown_html(symbol, interval, raw, close_ms), height=40)
st.plotly_chart(fig, width="stretch", config=dict(scrollZoom=True, displaylogo=False, displayModeBar="hover",
                                                  modeBarButtonsToRemove=["lasso2d", "select2d", "autoScale2d"]))
st.caption(f"{symbol} · {interval} · closed bars only · last closed bar {T[-1].tz_convert(tz):%d %b %Y %H:%M} ({tz}). "
           "Marks only appear inside the 'Scan last N bars' window (sidebar), exactly like the Pine script.")
