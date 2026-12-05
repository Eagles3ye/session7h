"""Python port of the Pine v6 indicator "HTF Sweep/Rejection + LTF BOS Bias".

Closed bars only. `run(chart, tf, frames, P)` returns a `Result` with everything the Streamlit page draws
(lines, labels, boxes, dots, A/V levels, table rows, entry events).

Supported chart timeframes: 30m, 2h, 4h, 1d (the Pine script also supports 1w, which needs monthly candles).
Mapping rules copied from Pine (request.security, lookahead_on + [1]): a chart bar only sees the values of the
LAST COMPLETED higher-timeframe bar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NAN = float("nan")
STEP = {"30m": pd.Timedelta(minutes=30), "2h": pd.Timedelta(hours=2), "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1), "1w": pd.Timedelta(days=7)}
SUPPORTED = ["30m", "2h", "4h", "1d"]


def isn(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


@dataclass
class Params:
    left: int = 1
    right: int = 1
    scan_bars: int = 30
    show_labels: bool = True
    show_lines: bool = True
    show_bos: bool = True
    show_inv: bool = True
    show_wick: bool = True
    show_body: bool = True
    show_entry: bool = True
    show_sess: bool = True
    show_box: bool = True
    use_wd: bool = True            # bias for 30m entry: "Weekly / Daily" (True) or "Daily / H4"
    ny_clock: bool = False
    lon_only: bool = True
    max_cisd: int = 6
    req_body: bool = True
    sl_buf: float = 0.0
    show_tp: bool = False
    rr: float = 2.0
    tz: str = "Asia/Kolkata"       # display timezone for the table date


@dataclass
class Result:
    T: pd.DatetimeIndex
    lines: list = field(default_factory=list)      # dict(x0,x1,y,color,dash,width)
    labels: list = field(default_factory=list)     # dict(x,y,text,color,bg,up(bool),size)
    boxes: list = field(default_factory=list)      # dict(start,end,high,low,name)
    dots: list = field(default_factory=list)       # dict(i,y,kind)  kind: wick_hi wick_lo body_hi body_lo
    levels: dict = field(default_factory=dict)     # {"A": array, "V": array} (nan outside window)
    table: list = field(default_factory=list)      # (key, value, colour-key)
    entries: list = field(default_factory=list)    # dict(i,time,kind,text)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------- helpers
def ms(idx) -> np.ndarray:
    return ((pd.DatetimeIndex(idx) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy("int64")


def to_ts(v) -> pd.Timestamp:
    return pd.Timestamp(int(v), unit="ms", tz="UTC")


def pivot_high(a: np.ndarray, L: int, R: int) -> np.ndarray:
    """ta.pivothigh: left side strictly lower, right side lower-or-equal; reported R bars late."""
    N = len(a)
    out = np.full(N, np.nan)
    for i in range(L + R, N):
        c = i - R
        if (a[c] > a[c - L:c]).all() and (a[c] >= a[c + 1:i + 1]).all():
            out[i] = a[c]
    return out


def pivot_low(a: np.ndarray, L: int, R: int) -> np.ndarray:
    N = len(a)
    out = np.full(N, np.nan)
    for i in range(L + R, N):
        c = i - R
        if (a[c] < a[c - L:c]).all() and (a[c] <= a[c + 1:i + 1]).all():
            out[i] = a[c]
    return out


def contain(t: np.ndarray, htf_open: np.ndarray) -> np.ndarray:
    """index of the HTF bar containing each timestamp (-1 before the first bar)."""
    return np.searchsorted(htf_open, t, side="right") - 1


def htf_signals(df: pd.DataFrame, L: int, R: int) -> dict:
    """Pine f_htf(), values per HTF bar *before* the [1] shift: sweeps, A/V rejections, A and V levels."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    N = len(df)
    ph = pivot_high(np.maximum(o, c), L, R)
    pl = pivot_low(np.minimum(o, c), L, R)
    swH, swL, rejA, rejV = (np.zeros(N, bool) for _ in range(4))
    A, V = np.full(N, np.nan), np.full(N, np.nan)
    a = v = NAN
    for k in range(N):
        if k > 0:
            swH[k] = h[k] > h[k - 1] and c[k] < h[k - 1]
            swL[k] = l[k] < l[k - 1] and c[k] > l[k - 1]
        rejA[k] = (not isn(a)) and h[k] >= a and max(o[k], c[k]) < a
        rejV[k] = (not isn(v)) and l[k] <= v and min(o[k], c[k]) > v
        if not isn(ph[k]):
            a = ph[k]
        if not isn(pl[k]):
            v = pl[k]
        A[k], V[k] = a, v
    return dict(swH=swH, swL=swL, rejA=rejA, rejV=rejV, high=h, low=l, time=ms(df.index).astype(float), A=A, V=V)


def map_prev(t: np.ndarray, htf_open: np.ndarray, arr: np.ndarray, fill=np.nan):
    """value of the last COMPLETED HTF bar for every timestamp in t."""
    k = contain(t, htf_open) - 1
    out = np.empty(len(t), dtype=arr.dtype if arr.dtype != bool else object)
    ok = k >= 0
    out[ok] = arr[k[ok]]
    out[~ok] = fill
    return out


def mapped_sig(t: np.ndarray, frame: pd.DataFrame, L: int, R: int) -> dict:
    s = htf_signals(frame, L, R)
    ho = ms(frame.index)
    m = {k: map_prev(t, ho, v, fill=(False if v.dtype == bool else np.nan)) for k, v in s.items()}
    for k in ("swH", "swL", "rejA", "rejV"):
        m[k] = np.array([bool(x) for x in m[k]])
    k = contain(t, ho)
    m["newH"] = np.concatenate([[False], k[1:] != k[:-1]])
    return m


# ---------------------------------------------------------------------------- bias engine (f_engine)
def run_engine(df: pd.DataFrame, tf_step: pd.Timedelta, sig: dict, P: Params) -> dict:
    """Stateful BOS/bias machine, one step per bar of `df` (the 'BOS timeframe')."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = ms(df.index)
    tc = t + int(tf_step / pd.Timedelta(milliseconds=1))
    N = len(df)
    L, R = P.left, P.right
    ePh = pivot_high(np.maximum(o, c), L, R)
    ePl = pivot_low(np.minimum(o, c), L, R)

    aLvl = vLvl = NAN
    aBar = vBar = None
    sLvl = sInv = sFrom = sInvT = sTime = NAN
    bLvl = bInv = bFrom = bInvT = bTime = NAN
    sDead = bDead = False
    d, state, src, srcTime = 0, 0, "None", NAN
    useLvl = useInv = confT = lvlT = invT = NAN
    hT = lT = pHiT = pLoT = NAN
    hh = ll = NAN

    out = {k: [] for k in ("dir", "state", "src", "srcTime", "useLvl", "useInv", "confT", "lvlT", "invT")}
    for n in range(N):
        newH = bool(sig["newH"][n])
        inW = n > N - 1 - P.scan_bars
        bearS = bool(sig["swH"][n] or sig["rejA"][n])
        bullS = bool(sig["swL"][n] or sig["rejV"][n])
        bearT = ("High sweep + A rejection" if sig["swH"][n] and sig["rejA"][n]
                 else "High sweep" if sig["swH"][n] else "A rejection")
        bullT = ("Low sweep + V rejection" if sig["swL"][n] and sig["rejV"][n]
                 else "Low sweep" if sig["swL"][n] else "V rejection")
        eTime = sig["time"][n]
        if newH or isn(hh):
            pHiT, pLoT = hT, lT
            hh, ll, hT, lT = h[n], l[n], float(t[n]), float(t[n])
        else:
            if h[n] > hh:
                hh, hT = h[n], float(t[n])
            if l[n] < ll:
                ll, lT = l[n], float(t[n])

        cl = c[n]
        # 1. opposite BOS (flip)
        if not isn(sInv) and cl > sInv:
            sDead = True
        if not isn(bInv) and cl < bInv:
            bDead = True
        if state == 2 and ((d == -1 and cl > useInv) or (d == 1 and cl < useInv)):
            flip = -d
            leg = min(o[n], cl) if flip == 1 else max(o[n], cl)
            legT = float(t[n])
            i = 1
            while i < 499 and n - i >= 0 and t[n - i] >= invT:
                x = min(o[n - i], c[n - i]) if flip == 1 else max(o[n - i], c[n - i])
                if (x <= leg) if flip == 1 else (x >= leg):
                    leg, legT = x, float(t[n - i])
                i += 1
            d, src, srcTime = flip, "Opposite BOS (flip)", float(t[n])
            useLvl, useInv, lvlT, invT, confT = useInv, leg, invT, legT, float(tc[n])

        # 2. new HTF signal (candle giving both directions ignored)
        fresh = False
        if inW and newH and bearS != bullS:
            newDir = -1 if bearS else 1
            if not (state == 2 and d == newDir):
                d, state = newDir, 1
                src = bearT if bearS else bullT
                srcTime = eTime
                useLvl = useInv = NAN
                fresh = True

        # 3. LTF BOS by candle close
        dn = (not isn(vLvl)) and cl < vLvl
        up = (not isn(aLvl)) and cl > aLvl
        if dn:
            legTop, legTopT = max(o[n], cl), float(t[n])
            for i in range(0, max(min(n - vBar, 499) - 1, 0) + 1):
                if n - i < 0:
                    break
                if max(o[n - i], c[n - i]) >= legTop:
                    legTop, legTopT = max(o[n - i], c[n - i]), float(t[n - i])
            sLvl, sInv, sInvT = vLvl, legTop, legTopT
            sFrom = float(t[max(n - min(n - vBar, 499), 0)])
            sTime, sDead, vLvl = float(t[n]), False, NAN
        if up:
            legBot, legBotT = min(o[n], cl), float(t[n])
            for i in range(0, max(min(n - aBar, 499) - 1, 0) + 1):
                if n - i < 0:
                    break
                if min(o[n - i], c[n - i]) <= legBot:
                    legBot, legBotT = min(o[n - i], c[n - i]), float(t[n - i])
            bLvl, bInv, bInvT = aLvl, legBot, legBotT
            bFrom = float(t[max(n - min(n - aBar, 499), 0)])
            bTime, bDead, aLvl = float(t[n]), False, NAN

        # 4. confirm
        if state == 1:
            okBear = d == -1 and not sDead and (dn or (fresh and not isn(sTime) and not isn(pHiT) and sTime >= pHiT))
            okBull = d == 1 and not bDead and (up or (fresh and not isn(bTime) and not isn(pLoT) and bTime >= pLoT))
            if okBear or okBull:
                state = 2
                useLvl = sLvl if okBear else bLvl
                useInv = sInv if okBear else bInv
                confT = float(tc[n]) if (dn if okBear else up) else float(t[n])
                lvlT = sFrom if okBear else bFrom
                invT = sInvT if okBear else bInvT

        # 5. store newly confirmed LTF pivots
        if not isn(ePh[n]):
            aLvl, aBar = ePh[n], n - R
        if not isn(ePl[n]):
            vLvl, vBar = ePl[n], n - R

        for k, v in zip(out, (d, state, src, srcTime, useLvl, useInv, confT, lvlT, invT)):
            out[k].append(v)
    return {k: (np.array(v, dtype=object) if k == "src" else np.array(v, dtype=float)) for k, v in out.items()}


def map_engine(t_chart: np.ndarray, run_df: pd.DataFrame, eng: dict) -> dict:
    """Chart bar sees the engine output of the last COMPLETED run bar (f_h4()/f_wd() use [1])."""
    k = contain(t_chart, ms(run_df.index)) - 1
    ok = k >= 0
    m = {}
    for key, arr in eng.items():
        if key == "src":
            col = np.full(len(t_chart), "None", dtype=object)
        else:
            col = np.full(len(t_chart), 0.0 if key in ("dir", "state") else np.nan)
        col[ok] = arr[k[ok]]
        m[key] = col
    return m


# ---------------------------------------------------------------------------- sessions
def _sess(s: str) -> tuple[int, int]:
    a, b = s.split("-")
    return int(a[:2]) * 60 + int(a[2:]), int(b[:2]) * 60 + int(b[2:])


def _in(m: np.ndarray, s: int, e: int) -> np.ndarray:
    return (m >= s) & (m < e) if s < e else (m >= s) | (m < e)


# ---------------------------------------------------------------------------- main
def run(chart: pd.DataFrame, tf: str, frames: dict, P: Params) -> Result:
    """chart: closed bars of timeframe `tf`; frames: closed '4h', '1d', '1w' DataFrames."""
    if tf not in SUPPORTED:
        raise ValueError(f"unsupported timeframe {tf}; use one of {SUPPORTED}")
    T = chart.index
    R = Result(T=T)
    N = len(chart)
    o, h, l, c = (chart[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = ms(T)
    step_c = STEP[tf]
    L, Rr = P.left, P.right
    inWin = np.arange(N) > N - 1 - P.scan_bars

    # chart-level HTF signal frame (marks, A/V lines) and BOS-engine configuration
    htf_name = {"30m": "1w" if P.use_wd else "1d", "2h": "1d", "4h": "1d", "1d": "1w"}[tf]
    htf_df = frames[htf_name]
    S = mapped_sig(t, htf_df, L, Rr)

    if tf in ("4h", "1d"):                       # engine runs on the chart bars
        run_df, tf_df, direct = chart, frames["1d" if tf == "4h" else "1w"], True
        run_step = step_c
    else:                                        # 2h / 30m: engine on a bigger bar, then [1]-mapped
        run_name, tf_name = ("1d", "1w") if (tf == "30m" and P.use_wd) else ("4h", "1d")
        run_df, tf_df, direct = frames[run_name], frames[tf_name], False
        run_step = STEP[run_name]
    tr = ms(run_df.index)
    ES = mapped_sig(tr, tf_df, L, Rr)
    eng = run_engine(run_df, run_step, ES, P)
    E = eng if direct else map_engine(t, run_df, eng)
    dr, stt, src, srcT, uL, uI, cT, lT_, iT = (E[k] for k in ("dir", "state", "src", "srcTime", "useLvl",
                                                              "useInv", "confT", "lvlT", "invT"))

    # HTF candle high/low times (for signal labels)
    newHtf = S["newH"]
    hh = ll = NAN
    hiT = loT = pHiT = pLoT = NAN

    htf_lbl: list = []                           # [dict(dir, ...)]
    bias_lines: list = []
    bias_lbls: list = []
    lastMark = NAN
    drawn = NAN
    inv_line = inv_text = None

    # sessions
    tzs = "America/New_York" if P.ny_clock else "Asia/Kolkata"
    loc = T.tz_convert(tzs)
    mins = (loc.hour * 60 + loc.minute).to_numpy()
    sa, sl_, sn = ("1900-0200", "0200-0900", "0900-1600") if P.ny_clock else ("0430-1130", "1130-1830", "1830-0130")
    inA, inL, inN = (_in(mins, *_sess(s)) for s in (sa, sl_, sn))
    aH = aL = lH = lL = nH = nL = NAN
    box = None
    boxOk = P.show_box and tf == "30m"
    bullRun = bearRun = NAN
    armS = armB = False
    cisdS = extS = cisdB = extB = NAN
    swS = swB = None
    profS = profB = ""
    lastProf = "none yet"

    def X(i):                                    # bar index -> timestamp (extrapolates)
        return T[i] if i < N else T[-1] + step_c * (i - N + 1)

    for n in range(N):
        # --- HTF candle extremes
        if newHtf[n] or isn(hh):
            pHiT, pLoT = hiT, loT
            hh, ll, hiT, loT = h[n], l[n], float(t[n]), float(t[n])
        else:
            if h[n] > hh:
                hh, hiT = h[n], float(t[n])
            if l[n] < ll:
                ll, loT = l[n], float(t[n])

        # --- HTF signal marks
        bearSig = bool(S["swH"][n] or S["rejA"][n])
        bullSig = bool(S["swL"][n] or S["rejV"][n])
        dTime = S["time"][n]
        if P.show_labels and inWin[n] and not isn(dTime) and dTime != (0 if isn(lastMark) else lastMark) \
                and (bearSig or bullSig):
            lastMark = dTime
            if bearSig:
                txt = ("High sweep + A rejection" if S["swH"][n] and S["rejA"][n]
                       else "High sweep" if S["swH"][n] else "A rejection")
                htf_lbl.append(dict(dir=-1, x=to_ts(dTime if isn(pHiT) else pHiT), y=float(S["high"][n]), text=txt,
                                    color="#ffffff", bg="#800000", up=False, size=9))
            if bullSig:
                txt = ("Low sweep + V rejection" if S["swL"][n] and S["rejV"][n]
                       else "Low sweep" if S["swL"][n] else "V rejection")
                htf_lbl.append(dict(dir=1, x=to_ts(dTime if isn(pLoT) else pLoT), y=float(S["low"][n]), text=txt,
                                    color="#ffffff", bg="#008080", up=True, size=9))

        # --- BOS / invalidation drawings
        if n > 0 and stt[n - 1] == 2 and inv_line is not None:
            inv_line["x1"] = T[n]
            inv_text["x"] = T[n]
        newConf = (not isn(cT[n])) and cT[n] != (0 if isn(drawn) else drawn)
        if newConf and stt[n] == 2:
            drawn = cT[n]
            bear = dr[n] == -1
            bias_lines.clear()
            bias_lbls.clear()
            htf_lbl[:] = [x for x in htf_lbl if x["dir"] != (1 if bear else -1)]
            if P.show_bos:
                bias_lines.append(dict(x0=to_ts(lT_[n]), x1=T[n], y=float(uL[n]), color="#f23645" if bear else "#089981",
                                       dash="solid", width=2))
            inv_line = inv_text = None
            if P.show_inv:
                inv_line = dict(x0=to_ts(iT[n]), x1=T[n], y=float(uI[n]), color="#787b86", dash="dash", width=2)
                inv_text = dict(x=T[n], y=float(uI[n]), text="invalid lvl", color="#787b86", bg=None, up=None,
                                size=9, left=True)
                bias_lines.append(inv_line)
                bias_lbls.append(inv_text)
            if P.show_labels:
                bias_lbls.append(dict(x=T[n], y=l[n] if bear else h[n], text="Bear BOS" if bear else "Bull BOS",
                                      color="#ffffff", bg="#f23645" if bear else "#089981", up=bear, size=9))

        # --- entry sweeps on H2 / H4
        confOk = (not isn(cT[n])) and stt[n] == 2
        if tf in ("2h", "4h") and n >= 2 and confOk and t[n - 1] >= cT[n]:
            if dr[n] == -1 and h[n - 1] > h[n - 2] and c[n - 1] < h[n - 2] and h[n] < h[n - 1]:
                if P.show_entry:
                    bias_lines.append(dict(x0=T[n - 2], x1=T[n - 1], y=h[n - 2], color="#f23645", dash="dot", width=2))
                    bias_lbls.append(dict(x=T[n - 1], y=h[n - 1], text="Sell sweep", color="#fff", bg="#f23645",
                                          up=False, size=9))
                R.entries.append(dict(i=n, time=T[n], kind="SELL sweep", text="Bearish bias: sweep high formed"))
            if dr[n] == 1 and l[n - 1] < l[n - 2] and c[n - 1] > l[n - 2] and l[n] > l[n - 1]:
                if P.show_entry:
                    bias_lines.append(dict(x0=T[n - 2], x1=T[n - 1], y=l[n - 2], color="#089981", dash="dot", width=2))
                    bias_lbls.append(dict(x=T[n - 1], y=l[n - 1], text="Buy sweep", color="#fff", bg="#089981",
                                          up=True, size=9))
                R.entries.append(dict(i=n, time=T[n], kind="BUY sweep", text="Bullish bias: sweep low formed"))

        # --- sessions
        newA = inA[n] and not (n > 0 and inA[n - 1])
        newL = inL[n] and not (n > 0 and inL[n - 1])
        newN = inN[n] and not (n > 0 and inN[n - 1])
        if inA[n]:
            aH = h[n] if newA else max(aH, h[n])
            aL = l[n] if newA else min(aL, l[n])
        if inL[n]:
            lH = h[n] if newL else max(lH, h[n])
            lL = l[n] if newL else min(lL, l[n])
        if inN[n]:
            nH = h[n] if newN else max(nH, h[n])
            nL = l[n] if newN else min(nL, l[n])

        def mx(a, b):
            return NAN if isn(a) or isn(b) else max(a, b)

        def mn(a, b):
            return NAN if isn(a) or isn(b) else min(a, b)
        refH = nH if inA[n] else aH if inL[n] else ((lH if P.lon_only else mx(aH, lH)) if inN[n] else lH)
        refL = nL if inA[n] else aL if inL[n] else ((lL if P.lon_only else mn(aL, lL)) if inN[n] else lL)

        if boxOk and (newA or newL or newN):
            name = "ASIA" if newA else "LONDON" if newL else "NEW YORK"
            box = dict(start=n, end=n, high=h[n], low=l[n], name=name)
            R.boxes.append(box)
        if boxOk and (inA[n] or inL[n] or inN[n]) and box is not None:
            box["high"], box["low"], box["end"] = max(box["high"], h[n]), min(box["low"], l[n]), n

        # --- session sweep + CISD (30m)
        if n > 0:
            if c[n] > o[n] and (c[n - 1] <= o[n - 1] or isn(bullRun)):
                bullRun = o[n]
            if c[n] < o[n] and (c[n - 1] >= o[n - 1] or isn(bearRun)):
                bearRun = o[n]
        elif c[n] > o[n]:
            bullRun = o[n]
        elif c[n] < o[n]:
            bearRun = o[n]
        allowS, allowB = stt[n] == 2 and dr[n] == -1, stt[n] == 2 and dr[n] == 1
        solid = (not P.req_body) or (h[n] > l[n] and abs(c[n] - o[n]) / (h[n] - l[n]) >= 0.4)
        sessProf = ("Asia reversal" if inA[n] else "London reversal" if inL[n]
                    else "New York reversal" if inN[n] else "Off-session")
        if newA:
            lastProf = "none yet"
        if tf == "30m" and P.show_sess:
            if allowS and not isn(refH) and h[n] > refH and c[n] < refH:
                armS, profS, swS, extS = True, sessProf, n, h[n]
                cisdS = o[n] if c[n] > o[n] else (l[n] if isn(bullRun) else bullRun)
                bias_lbls.append(dict(x=T[n], y=h[n], text="Sweep", color="#f23645", bg="rgba(242,54,69,0.2)",
                                      up=False, size=9))
            if allowB and not isn(refL) and l[n] < refL and c[n] > refL:
                armB, profB, swB, extB = True, sessProf, n, l[n]
                cisdB = o[n] if c[n] < o[n] else (h[n] if isn(bearRun) else bearRun)
                bias_lbls.append(dict(x=T[n], y=l[n], text="Sweep", color="#089981", bg="rgba(8,153,129,0.2)",
                                      up=True, size=9))
            if armS:
                extS = max(extS, h[n])
                if n - swS > P.max_cisd or not allowS:
                    armS = False
            if armB:
                extB = min(extB, l[n])
                if n - swB > P.max_cisd or not allowB:
                    armB = False
            if armS and n > swS and c[n] < cisdS and c[n] < o[n] and solid:
                armS = False
                sl = extS + P.sl_buf
                lastProf = profS + " (SELL)"
                txt = f"SELL - {profS}<br>Entry: {c[n]:.5g}<br>SL: {sl:.5g}"
                if P.show_tp:
                    txt += f"<br>TP: {c[n] - P.rr * (sl - c[n]):.5g}"
                bias_lines.append(dict(x0=T[swS], x1=T[n], y=cisdS, color="#f23645", dash="solid", width=2))
                bias_lines.append(dict(x0=T[swS], x1=X(n + 3), y=sl, color="#f23645", dash="dot", width=1))
                bias_lbls.append(dict(x=T[n], y=h[n], text=txt, color="#fff", bg="#f23645", up=False, size=10))
                R.entries.append(dict(i=n, time=T[n], kind="SESSION SELL", text=f"30m CISD sell · {profS} · entry {c[n]:.5g} · SL {sl:.5g}"))
            if armB and n > swB and c[n] > cisdB and c[n] > o[n] and solid:
                armB = False
                sl = extB - P.sl_buf
                lastProf = profB + " (BUY)"
                txt = f"BUY - {profB}<br>Entry: {c[n]:.5g}<br>SL: {sl:.5g}"
                if P.show_tp:
                    txt += f"<br>TP: {c[n] + P.rr * (c[n] - sl):.5g}"
                bias_lines.append(dict(x0=T[swB], x1=T[n], y=cisdB, color="#089981", dash="solid", width=2))
                bias_lines.append(dict(x0=T[swB], x1=X(n + 3), y=sl, color="#089981", dash="dot", width=1))
                bias_lbls.append(dict(x=T[n], y=l[n], text=txt, color="#fff", bg="#089981", up=True, size=10))
                R.entries.append(dict(i=n, time=T[n], kind="SESSION BUY", text=f"30m CISD buy · {profB} · entry {c[n]:.5g} · SL {sl:.5g}"))

    R.lines = bias_lines
    R.labels = htf_lbl + bias_lbls

    # --- dots (pivot is shown only if the bar that confirms it is inside the scan window)
    for kind, arr, show in (("wick_hi", pivot_high(h, L, Rr), P.show_wick), ("wick_lo", pivot_low(l, L, Rr), P.show_wick),
                            ("body_hi", pivot_high(np.maximum(o, c), L, Rr), P.show_body),
                            ("body_lo", pivot_low(np.minimum(o, c), L, Rr), P.show_body)):
        if not show:
            continue
        for n in np.where(~np.isnan(arr))[0]:
            if inWin[n]:
                R.dots.append(dict(i=int(n) - Rr, y=float(arr[n]), kind=kind))

    # --- HTF A/V levels
    if P.show_lines:
        R.levels = {"A": np.where(inWin, S["A"], np.nan), "V": np.where(inWin, S["V"], np.nan)}

    # --- table
    last = N - 1
    d_, s_ = int(dr[last]), int(stt[last])
    side = "BEARISH" if d_ == -1 else "BULLISH" if d_ == 1 else "NONE"
    status = " (waiting BOS)" if s_ == 1 else " (confirmed)" if s_ == 2 else ""
    pair = {"30m": "W / D1 (30m entry)" if P.use_wd else "D1 / H4 (30m entry)", "2h": "D1 / H4 (H2 entry)",
            "4h": "D1 / H4", "1d": "W / D1"}[tf]
    fmtp = lambda v: "-" if isn(v) else (f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.3f}" if abs(v) >= 10 else f"{v:.5f}")
    R.table = [
        ("HTF source", str(src[last]), "dim"),
        ("HTF date", "-" if isn(srcT[last]) else to_ts(srcT[last]).tz_convert(P.tz).strftime("%Y-%m-%d"), "dim"),
        ("LTF BOS level", fmtp(uL[last]), "dim"),
        ("Invalidation", fmtp(uI[last]), "dim"),
        ("Bias", side + status, "bull" if d_ == 1 else "bear" if d_ == -1 else "dim"),
        ("HTF / LTF", pair, "dim"),
        ("Session entry", "Off" if not P.show_sess else "Use 30m" if tf != "30m" else "SELL only" if (s_ == 2 and d_ == -1)
         else "BUY only" if (s_ == 2 and d_ == 1) else "Waiting for bias", "dim"),
        ("Profile today", lastProf if tf == "30m" and P.show_sess else "-", "dim"),
    ]
    R.info = dict(dir=d_, state=s_, n=N)
    return R
