"""Anti-chop, round-number, correlation, and IST session filters (Sections 3.3 & 4.1)."""

from __future__ import annotations

from datetime import datetime, time
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


def passes_overlap_chop_filter(
    df_closed: pd.DataFrame,
    max_overlap_pct: float = 0.65,
    min_4bar_range_atr: float = 1.2,
) -> tuple[bool, str]:
    """Reject entries if last 4 closed candles have >65% range overlap or <1.2 * ATR(14) span."""
    if len(df_closed) < 4:
        return False, "Insufficient bars for 4-bar chop check"

    last4 = df_closed.iloc[-4:]
    atr = float(last4.iloc[-1].get("atr_14", 0.0))
    if atr <= 0:
        return False, "ATR <= 0"

    combined_range = float(last4["high"].max() - last4["low"].min())
    if combined_range < min_4bar_range_atr * atr:
        return False, f"4-bar range {combined_range:.2f} < {min_4bar_range_atr} * ATR ({atr:.2f})"

    # Measure pairwise range overlap across adjacent closed bars
    overlaps = []
    for idx in range(1, 4):
        prev_bar = last4.iloc[idx - 1]
        curr_bar = last4.iloc[idx]
        inter = max(0.0, min(float(prev_bar["high"]), float(curr_bar["high"])) - max(float(prev_bar["low"]), float(curr_bar["low"])))
        min_rng = max(min(float(prev_bar["high"] - prev_bar["low"]), float(curr_bar["high"] - curr_bar["low"])), 1e-9)
        overlaps.append(inter / min_rng)

    avg_overlap = sum(overlaps) / len(overlaps)
    if avg_overlap > max_overlap_pct:
        return False, f"Candle overlap {avg_overlap:.2%} > {max_overlap_pct:.0%}"

    return True, "OK"


def passes_round_number_filter(
    entry_price: float,
    stop_loss: float,
    side: str,
    step: float,
    min_r_clearance: float = 1.0,
) -> tuple[bool, str]:
    """Block entry if an opposing psychological round level lies closer than 1.0R."""
    risk = abs(entry_price - stop_loss)
    if risk <= 0 or step <= 0:
        return False, "Invalid risk/step"

    if side == "BUY":
        next_level = ((entry_price // step) + 1) * step
        dist = next_level - entry_price
    else:
        next_level = (entry_price // step) * step
        if next_level == entry_price:
            next_level -= step
        dist = entry_price - next_level

    if dist < min_r_clearance * risk:
        return False, f"Opposing round level {next_level:.2f} is {dist/risk:.2f}R away (< {min_r_clearance}R)"
    return True, "OK"


def _parse_hhmm(hhmm: str) -> time:
    h, m = map(int, hhmm.split(":"))
    return time(h, m)


def passes_session_filter(
    ts: datetime,
    sessions_ist: Iterable[Iterable[str]],
    news_events_ist: Optional[Iterable[datetime]] = None,
    news_blackout_min: int = 15,
) -> tuple[bool, str]:
    """Allow trading only within configured IST session windows and outside news blackouts."""
    if ts.tzinfo is None:
        ts_ist = ts.replace(tzinfo=IST)
    else:
        ts_ist = ts.astimezone(IST)

    cur_t = ts_ist.time()
    in_window = False
    for start_str, end_str in sessions_ist:
        s_t = _parse_hhmm(start_str)
        e_t = _parse_hhmm(end_str)
        if s_t <= cur_t <= e_t:
            in_window = True
            break

    if not in_window:
        return False, f"Outside IST session window ({cur_t.strftime('%H:%M')} IST)"

    if news_events_ist:
        for ev in news_events_ist:
            ev_ist = ev.replace(tzinfo=IST) if ev.tzinfo is None else ev.astimezone(IST)
            if abs((ts_ist - ev_ist).total_seconds()) <= news_blackout_min * 60:
                return False, f"News blackout +/-{news_blackout_min}m"

    return True, "OK"


def passes_correlation_filter(
    side: str,
    corr_df_closed: Optional[pd.DataFrame],
    correlation_sign: int = -1,
) -> tuple[bool, str]:
    """Verify correlated market does not contradict the primary trade direction."""
    if corr_df_closed is None or len(corr_df_closed) < 4:
        return True, "No correlated feed provided; skipped"

    last = corr_df_closed.iloc[-1]
    prev = corr_df_closed.iloc[-2]
    is_corr_surging_up = float(last["close"]) > float(last["open"]) and float(last["close"]) > float(prev["high"])
    is_corr_dumping_down = float(last["close"]) < float(last["open"]) and float(last["close"]) < float(prev["low"])

    if correlation_sign < 0:
        # Inverse asset (e.g. DXY vs XAUUSD): block Gold BUY if DXY is surging up
        if side == "BUY" and is_corr_surging_up:
            return False, "Inverse correlated asset surging bullish"
        if side == "SELL" and is_corr_dumping_down:
            return False, "Inverse correlated asset dumping bearish"
    else:
        # Positive correlation (e.g. BankNifty vs Nifty): block BUY if correlated asset dumps
        if side == "BUY" and is_corr_dumping_down:
            return False, "Positively correlated index rejecting/bearish"
        if side == "SELL" and is_corr_surging_up:
            return False, "Positively correlated index surging bullish"

    return True, "OK"
