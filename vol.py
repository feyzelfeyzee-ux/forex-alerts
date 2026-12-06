"""Volatility ranking for alerts, from real price history (Yahoo Finance, free).

For scheduled events with known dates (FOMC, NFP) it measures how often each
asset made an unusually big move in the 4 hours after past releases.
For other news (geopolitics etc.) there is no dated history, so it only shows
how volatile each market is right now compared with its own normal."""
import logging
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger("vol")
NY = ZoneInfo("America/New_York")

ASSETS = {
    "Gold": "GC=F",
    "Crude Oil": "CL=F",
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    "DXY": "DX-Y.NYB",
}

# FOMC decision days (14:00 New York). Verify against federalreserve.gov.
# Symbols the AI is allowed to use -> (display name, Yahoo ticker)
AI_SYMBOLS = {
    "XAUUSD": ("Gold", "GC=F"), "USOIL": ("Crude Oil", "CL=F"),
    "BTCUSD": ("Bitcoin", "BTC-USD"), "ETHUSD": ("Ethereum", "ETH-USD"),
    "EURUSD": ("EURUSD", "EURUSD=X"), "GBPUSD": ("GBPUSD", "GBPUSD=X"),
    "USDJPY": ("USDJPY", "USDJPY=X"), "AUDUSD": ("AUDUSD", "AUDUSD=X"),
    "USDCAD": ("USDCAD", "USDCAD=X"), "USDCHF": ("USDCHF", "USDCHF=X"),
    "DXY": ("DXY", "DX-Y.NYB"),
}
MIN_SETUP_SAMPLE = 100   # past look-alike chart setups needed
MIN_HIT_RATE = 0.55      # past hit rate needed to call a signal "confirmed"

FOMC_DATES = [
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
]
BIG_MOVE_FACTOR = 1.5  # "big" = more than 1.5x the asset's normal 4-hour range
MIN_SAMPLE = 6

_cache = {}


def _load(sym, period):
    key = (sym, period)
    if key in _cache:
        return _cache[key]
    df = yf.download(sym, period=period, interval="1h", progress=False, auto_adjust=True)
    if df is None or df.empty:
        _cache[key] = None
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    idx = df.index
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    _cache[key] = df
    return df


def event_times(kind):
    """UTC release times of past events, last ~700 days."""
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=700)
    out = []
    if kind == "FOMC":
        for d in FOMC_DATES:
            y, m, dd = map(int, d.split("-"))
            out.append(datetime(y, m, dd, 14, 0, tzinfo=NY).astimezone(timezone.utc))
    elif kind == "NFP":  # first Friday of the month, 08:30 New York
        y, m = start.year, start.month
        while (y, m) <= (now.year, now.month):
            d = date(y, m, 1)
            d += timedelta(days=(4 - d.weekday()) % 7)
            out.append(datetime(d.year, d.month, d.day, 8, 30, tzinfo=NY).astimezone(timezone.utc))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return [t for t in out if start <= t < now - timedelta(hours=6)]


def event_stats(kind, sym):
    """(share of past events with a big 4h move, number of events used)."""
    df = _load(sym, "730d")
    if df is None or len(df) < 500:
        return None
    base = df["Close"].shift(1)
    fwd_hi = df["High"].rolling(4).max().shift(-3)
    fwd_lo = df["Low"].rolling(4).min().shift(-3)
    rng = ((fwd_hi - fwd_lo) / base).dropna()
    if rng.empty:
        return None
    thresh = BIG_MOVE_FACTOR * rng.median()
    big = n = 0
    for t in event_times(kind):
        t0 = t.replace(minute=0, second=0, microsecond=0)
        if t0 not in rng.index:
            continue  # market closed / no data
        n += 1
        big += rng.loc[t0] > thresh
    return (big / n, n) if n else None


def live_ratio(sym):
    """Current average hourly range vs the asset's own 30-day median."""
    df = _load(sym, "30d")
    if df is None or len(df) < 100:
        return None
    r = (df["High"] - df["Low"]) / df["Close"]
    now = r.tail(6).mean()
    normal = r.rolling(6).mean().median()
    return float(now / normal) if normal else None


def describe(kind=None):
    rows = []
    for name, sym in ASSETS.items():
        try:
            live = live_ratio(sym)
            st = event_stats(kind, sym) if kind in ("FOMC", "NFP") else None
        except Exception as e:  # network / Yahoo hiccup: skip this asset
            log.warning("vol skip %s: %s", name, e)
            continue
        rows.append((name, live, st))
    if not rows:
        return ""
    if kind in ("FOMC", "NFP") and any(r[2] for r in rows):
        rows = [r for r in rows if r[2]]
        rows.sort(key=lambda r: r[2][0], reverse=True)
        lines = [f"📊 Chance of a big move after {kind} (past releases, 4h window):"]
        for i, (name, live, (p, n)) in enumerate(rows, 1):
            low = " (low sample)" if n < MIN_SAMPLE else ""
            now = f" · now ×{live:.1f}" if live else ""
            lines.append(f"{i}. {name}: {p * 100:.0f}% of {n} events{low}{now}")
        lines.append("Past frequency, not a prediction.")
        return "\n".join(lines)
    rows = [r for r in rows if r[1]]
    rows.sort(key=lambda r: r[1], reverse=True)
    lines = ["📊 Volatility now vs normal (no dated history for this news type):"]
    for i, (name, live, _) in enumerate(rows, 1):
        lines.append(f"{i}. {name}: ×{live:.1f}")
    return "\n".join(lines)


def _indicators(df):
    c = df["Close"]
    ema20, ema50 = c.ewm(span=20).mean(), c.ewm(span=50).mean()
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    trend = pd.Series(np.where((c > ema20) & (ema20 > ema50), 1,
                      np.where((c < ema20) & (ema20 < ema50), -1, 0)), index=c.index)
    zone = pd.Series(np.where(rsi < 30, -1, np.where(rsi > 70, 1, 0)), index=c.index)
    prev = c.shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return c, rsi, trend, zone, tr.rolling(14).mean()


def tech_state(sym):
    """Current price + chart state, and how look-alike past setups played out
    over the following 4 hours (up-move frequency and sample size)."""
    df = _load(sym, "730d")
    if df is None or len(df) < 500:
        return None
    c, rsi, trend, zone, _ = _indicators(df)
    fwd = c.shift(-4) / c - 1
    same = (trend == trend.iloc[-1]) & (zone == zone.iloc[-1]) & fwd.notna()
    n = int(same.sum())
    p_up = float((fwd[same] > 0).mean()) if n else None
    age_min = (datetime.now(timezone.utc) - df.index[-1].to_pydatetime()).total_seconds() / 60
    return {"price": float(c.iloc[-1]), "age_min": age_min, "trend": int(trend.iloc[-1]),
            "rsi": float(rsi.iloc[-1]), "p_up": p_up, "n": n}


def _fmt(ticker, d):
    if ticker.endswith("=X"):
        pip = 0.01 if "JPY" in ticker else 0.0001
        return f"{d / pip:.0f} pips"
    return f"{d:.4g}"


def level_lines(ticker, direction):
    """Stop-loss / take-profit options from volatility (ATR) and from how far
    look-alike past setups actually travelled within 4 hours."""
    df = _load(ticker, "730d")
    c, _, trend, zone, atr = _indicators(df)
    entry, a = float(c.iloc[-1]), float(atr.iloc[-1])
    if not a or np.isnan(a):
        return []
    fh = df["High"].rolling(4).max().shift(-4)
    fl = df["Low"].rolling(4).min().shift(-4)
    mfe, mae = ((fh - c) / c, (c - fl) / c) if direction == 1 else ((c - fl) / c, (fh - c) / c)
    same = (trend == trend.iloc[-1]) & (zone == zone.iloc[-1]) & mfe.notna()
    mfe_s, mae_s = mfe[same], mae[same]
    if len(mfe_s) < MIN_SETUP_SAMPLE:
        return []
    sl = {"tight": 1.0 * a, "standard": 1.5 * a, "wide": 2.0 * a}
    recent = df.tail(12)
    swing = (entry - float(recent["Low"].min()) + 0.25 * a) if direction == 1 \
        else (float(recent["High"].max()) - entry + 0.25 * a)
    if 0.5 * a <= swing <= 3 * a:
        sl["swing"] = swing
    sl_txt = " · ".join(
        f"{k} {_fmt(ticker, d)} (hit in {(mae_s > d / entry).mean() * 100:.0f}%)" for k, d in sl.items())
    r = sl["standard"]
    tps = {"1R": r, "2R": 2 * r, "Max": float(mfe_s.quantile(0.75)) * entry}
    tps = dict(sorted(tps.items(), key=lambda kv: kv[1]))
    tp_txt = " · ".join(
        f"{k} {_fmt(ticker, d)} (reached in {(mfe_s >= d / entry).mean() * 100:.0f}%)" for k, d in tps.items())
    side = "buy" if direction == 1 else "sell"
    return [f"   🎯 {side} entry ≈ {entry:.5g} (Yahoo price; apply these distances to YOUR broker price)",
            f"   SL options: {sl_txt}",
            f"   TP options: {tp_txt}",
            "   % = how often similar past setups got that far within 4h."]


def verdict_lines(assets):
    """Combine the AI's news view with the chart and past look-alike setups.
    A direction is only called 'confirmed' when all three agree."""
    names = {1: "uptrend", -1: "downtrend", 0: "no clear trend"}
    out = []
    for a in assets:
        sym = AI_SYMBOLS.get(str(a.get("symbol", "")).upper())
        bias = a.get("bias")
        if not sym or bias not in ("bullish", "bearish", "neutral"):
            continue
        name, ticker = sym
        try:
            ts = tech_state(ticker)
        except Exception as e:
            log.warning("tech skip %s: %s", name, e)
            ts = None
        if not ts or ts["p_up"] is None:
            out.append(f"• {name}: chart data unavailable — no confirmation")
            continue
        want = 1 if bias == "bullish" else -1 if bias == "bearish" else 0
        hit = ts["p_up"] if bias == "bullish" else 1 - ts["p_up"]
        head = (f"• {name} {ts['price']:.4g} (data ~{ts['age_min']:.0f} min old) · "
                f"{names[ts['trend']]}, RSI {ts['rsi']:.0f}")
        hist = f"past look-alike setups: {ts['p_up'] * 100:.0f}% up / {(1 - ts['p_up']) * 100:.0f}% down (n={ts['n']})"
        if bias == "neutral":
            out.append(f"{head}\n   News neutral → no signal. {hist}")
        elif ts["trend"] == want and ts["n"] >= MIN_SETUP_SAMPLE and hit >= MIN_HIT_RATE:
            block = (f"{head}\n   ✅ {bias.upper()} confirmed: news + chart agree, "
                     f"{hit * 100:.0f}% of {ts['n']} similar setups moved this way. {hist}")
            try:
                block += "\n" + "\n".join(level_lines(ticker, want))
            except Exception as e:
                log.warning("levels skip %s: %s", name, e)
            out.append(block)
        else:
            why = ("chart disagrees" if ts["trend"] != want else
                   "history not strong enough" if ts["n"] >= MIN_SETUP_SAMPLE else "too few past setups")
            out.append(f"{head}\n   ⚠️ News says {bias}, NOT confirmed ({why}). {hist}")
    return out
