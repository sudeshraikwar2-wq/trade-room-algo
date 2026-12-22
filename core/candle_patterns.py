"""Entry candlestick pattern recognition and exclusion rules (Section 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import pandas as pd

Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class CandleSignal:
    pattern: str
    side: Side
    touches_ema_zone: bool


def candle_metrics(row: pd.Series) -> dict[str, float]:
    """Compute body, total range, upper wick, and lower wick for a candle."""
    o = float(row["open"])
    h = float(row["high"])
    l = float(row["low"])
    c = float(row["close"])
    body = abs(c - o)
    rng = max(h - l, 1e-9)
    u_wick = h - max(o, c)
    l_wick = min(o, c) - l
    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "body": body,
        "rng": rng,
        "u_wick": u_wick,
        "l_wick": l_wick,
    }


def is_neutral_doji(row: pd.Series) -> bool:
    """Strictly ban neutral Doji traps: body/rng <= 0.10 and both wicks >= 0.30 * rng."""
    m = candle_metrics(row)
    return (
        (m["body"] / m["rng"]) <= 0.10
        and m["u_wick"] >= 0.30 * m["rng"]
        and m["l_wick"] >= 0.30 * m["rng"]
    )


def has_five_candle_exhaustion(df_closed: pd.DataFrame, side: Side) -> bool:
    """Block chasing if 5+ consecutive same-color candles already printed before/including trigger."""
    if len(df_closed) < 5:
        return False
    tail = df_closed.iloc[-5:]
    if side == "BUY":
        return bool((tail["close"] > tail["open"]).all())
    return bool((tail["close"] < tail["open"]).all())


def candle_touches_ema_zone(row: pd.Series) -> bool:
    """Check whether the candle touches, pierces, or reclaims the 9/15 EMA zone."""
    h = float(row["high"])
    l = float(row["low"])
    o = float(row["open"])
    c = float(row["close"])
    ema9 = float(row["ema_9"])
    ema15 = float(row["ema_15"])
    zone_low = min(ema9, ema15)
    zone_high = max(ema9, ema15)

    overlaps_zone = (l <= zone_high) and (h >= zone_low)
    reclaims_up = (o <= ema15) and (c > ema9 and c > ema15)
    reclaims_down = (o >= ema15) and (c < ema9 and c < ema15)
    return overlaps_zone or reclaims_up or reclaims_down


def detect_entry_candle(
    df_closed: pd.DataFrame,
    allow_buy: bool,
    allow_sell: bool,
) -> Optional[CandleSignal]:
    """Evaluate the last closed candle in df_closed against The Trade Room's 3 entry setups."""
    if len(df_closed) < 2:
        return None

    curr = df_closed.iloc[-1]
    prev = df_closed.iloc[-2]

    if is_neutral_doji(curr):
        return None

    if not candle_touches_ema_zone(curr):
        return None

    m = candle_metrics(curr)
    pm = candle_metrics(prev)
    avg_body_10 = float(curr.get("avg_body_10", m["body"]))
    ema9 = float(curr["ema_9"])
    ema15 = float(curr["ema_15"])

    # 1. Pin Bar / Hammer / Dragonfly-Gravestone (color-agnostic)
    if allow_buy and m["body"] > 0:
        close_in_top_35 = m["close"] >= (m["low"] + 0.65 * m["rng"])
        if m["l_wick"] >= 2.0 * m["body"] and m["u_wick"] <= 0.25 * m["rng"] and close_in_top_35:
            return CandleSignal(pattern="PIN_BAR_HAMMER", side="BUY", touches_ema_zone=True)

    if allow_sell and m["body"] > 0:
        close_in_bottom_35 = m["close"] <= (m["low"] + 0.35 * m["rng"])
        if m["u_wick"] >= 2.0 * m["body"] and m["l_wick"] <= 0.25 * m["rng"] and close_in_bottom_35:
            return CandleSignal(pattern="PIN_BAR_SHOOTING_STAR", side="SELL", touches_ema_zone=True)

    # 2. Full-Body Engulfing
    is_green = m["close"] > m["open"]
    is_red = m["close"] < m["open"]
    prev_is_red = pm["close"] < pm["open"]
    prev_is_green = pm["close"] > pm["open"]

    if allow_buy and is_green and prev_is_red:
        engulfs_prior_body = (m["open"] <= pm["close"]) and (m["close"] >= pm["open"])
        if (m["body"] / m["rng"]) >= 0.65 and m["l_wick"] <= 0.20 * m["rng"] and engulfs_prior_body:
            return CandleSignal(pattern="FULL_BODY_ENGULFING", side="BUY", touches_ema_zone=True)

    if allow_sell and is_red and prev_is_green:
        engulfs_prior_body = (m["open"] >= pm["close"]) and (m["close"] <= pm["open"])
        if (m["body"] / m["rng"]) >= 0.65 and m["u_wick"] <= 0.20 * m["rng"] and engulfs_prior_body:
            return CandleSignal(pattern="FULL_BODY_ENGULFING", side="SELL", touches_ema_zone=True)

    # 3. Big Bar / EMA Reclaim
    if allow_buy and is_green:
        if (
            m["body"] >= 1.2 * avg_body_10
            and m["open"] <= ema15
            and m["close"] > ema9
            and m["close"] > ema15
        ):
            return CandleSignal(pattern="BIG_BAR_EMA_RECLAIM", side="BUY", touches_ema_zone=True)

    if allow_sell and is_red:
        if (
            m["body"] >= 1.2 * avg_body_10
            and m["open"] >= ema15
            and m["close"] < ema9
            and m["close"] < ema15
        ):
            return CandleSignal(pattern="BIG_BAR_EMA_RECLAIM", side="SELL", touches_ema_zone=True)

    return None
