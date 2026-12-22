"""Signal Engine combining all closed-bar indicator, pattern, filter, and risk gates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Optional

import pandas as pd

from core.candle_patterns import detect_entry_candle, has_five_candle_exhaustion
from core.indicators import add_indicators, check_trend_regime
from core.market_filters import (
    passes_correlation_filter,
    passes_overlap_chop_filter,
    passes_round_number_filter,
    passes_session_filter,
)
from core.risk_manager import RiskManager, Side


@dataclass(frozen=True)
class TradeSignal:
    symbol: str
    profile_name: str
    side: Side
    pattern: str
    candle_time: datetime
    entry_price: float
    stop_loss: float
    tp1: float
    tp2: float
    position_size: float
    risk_pct: float
    adx_14: float
    slope_deg_9: float
    slope_deg_15: float
    ema_9: float
    ema_15: float
    ema_200: float
    atr_14: float
    reason: str = "ALL_GATES_PASSED"


@dataclass(frozen=True)
class CrossoverAlert:
    symbol: str
    timeframe: str
    direction: Literal["BULLISH", "BEARISH"]
    candle_time: datetime
    close_price: float
    ema_9: float
    ema_15: float
    adx_14: float
    adx_min: float
    plus_di: float
    minus_di: float


def detect_ema_crossover_alert(
    df_closed: pd.DataFrame,
    symbol: str,
    timeframe: str = "5min",
    adx_min: float = 20.0,
) -> tuple[Optional[CrossoverAlert], str]:
    """
    Detect a 9 EMA / 15 EMA crossover on the last closed bar (zero repainting)
    ONLY when Wilder's ADX(14) >= adx_min (trending condition).
    Returns no trade entry, SL, TP, or sizing fields.
    """
    if len(df_closed) < 20:
        return None, "Insufficient warmup bars"

    prev = df_closed.iloc[-2]
    curr = df_closed.iloc[-1]

    prev_e9 = float(prev["ema_9"])
    prev_e15 = float(prev["ema_15"])
    curr_e9 = float(curr["ema_9"])
    curr_e15 = float(curr["ema_15"])
    adx = float(curr["adx_14"])

    bullish_cross = (prev_e9 <= prev_e15) and (curr_e9 > curr_e15)
    bearish_cross = (prev_e9 >= prev_e15) and (curr_e9 < curr_e15)

    if not bullish_cross and not bearish_cross:
        state = "EMA9>EMA15" if curr_e9 > curr_e15 else "EMA9<=EMA15"
        return None, f"No 9/15 EMA crossover ({state}, ADX={adx:.1f})"

    if adx < adx_min:
        cross_lbl = "Bullish" if bullish_cross else "Bearish"
        return None, f"{cross_lbl} crossover ignored: ADX {adx:.1f} < {adx_min} (not trending)"

    ts = curr["datetime"]
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()

    return (
        CrossoverAlert(
            symbol=symbol,
            timeframe=timeframe,
            direction="BULLISH" if bullish_cross else "BEARISH",
            candle_time=ts,
            close_price=float(curr["close"]),
            ema_9=curr_e9,
            ema_15=curr_e15,
            adx_14=adx,
            adx_min=adx_min,
            plus_di=float(curr.get("plus_di", 0.0)),
            minus_di=float(curr.get("minus_di", 0.0)),
        ),
        "OK",
    )


class SignalEngine:
    """Evaluates strictly on closed bars (never on forming bars) to guarantee zero repainting."""

    def __init__(self, profile: dict[str, Any], risk_manager: RiskManager) -> None:
        self.profile = profile
        self.risk = risk_manager

    def prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all strategy indicators on OHLCV dataframe."""
        return add_indicators(
            df,
            ema_fast=int(self.profile["ema_fast"]),
            ema_slow=int(self.profile["ema_slow"]),
            ema_trend=int(self.profile["ema_trend"]),
            atr_period=int(self.profile["atr_period"]),
            adx_period=int(self.profile["adx_period"]),
        )

    def evaluate_closed_slice(
        self,
        df_closed: pd.DataFrame,
        estimated_entry_price: Optional[float] = None,
        corr_df_closed: Optional[pd.DataFrame] = None,
        news_events_ist: Optional[list[datetime]] = None,
    ) -> tuple[Optional[TradeSignal], str]:
        """
        Evaluate the last bar of df_closed (which represents df.iloc[-2] in live mode).
        Returns (TradeSignal, 'OK') if every gate passes, else (None, rejection_reason).
        """
        if len(df_closed) < 20:
            return None, "Insufficient warmup bars"

        last = df_closed.iloc[-1]
        ts = last["datetime"]
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()

        # 1. Session & news blackout filter
        sess_ok, sess_msg = passes_session_filter(
            ts,
            sessions_ist=self.profile["sessions_ist"],
            news_events_ist=news_events_ist,
            news_blackout_min=int(self.profile.get("news_blackout_min", 15)),
        )
        if not sess_ok:
            return None, sess_msg

        # 2. Risk circuit breakers
        can_trade, risk_msg = self.risk.can_open_trade()
        if not can_trade:
            return None, risk_msg

        # 3. Macro trend, EMA alignment, ADX(14), 30 deg ATR-normalized slope
        buy_ok, sell_ok, trend_msg = check_trend_regime(
            last,
            use_ema_trend=bool(self.profile.get("use_ema_trend", True)),
            adx_min=float(self.profile["adx_min"]),
            min_slope_fast=float(self.profile["min_slope_deg_fast"]),
            min_slope_slow=float(self.profile["min_slope_deg_slow"]),
        )
        if not buy_ok and not sell_ok:
            return None, trend_msg

        # 4. Overlapping candle chop detector
        chop_ok, chop_msg = passes_overlap_chop_filter(
            df_closed,
            max_overlap_pct=float(self.profile.get("max_overlap_pct", 0.65)),
            min_4bar_range_atr=float(self.profile.get("min_4bar_range_atr", 1.2)),
        )
        if not chop_ok:
            return None, chop_msg

        # 5. Entry candlestick rules + Doji ban
        candle_sig = detect_entry_candle(df_closed, allow_buy=buy_ok, allow_sell=sell_ok)
        if candle_sig is None:
            return None, "No qualifying entry candle at 9/15 EMA zone"

        # 6. 5-Candle Exhaustion rule
        if has_five_candle_exhaustion(df_closed.iloc[:-1], candle_sig.side):
            return None, "5-candle exhaustion rule triggered"

        # 7. Dual-instrument correlation check
        corr_ok, corr_msg = passes_correlation_filter(
            candle_sig.side,
            corr_df_closed=corr_df_closed,
            correlation_sign=int(self.profile.get("correlation_sign", -1)),
        )
        if not corr_ok:
            return None, corr_msg

        # 8. Risk sizing & ATR SL bounds
        entry_px = float(estimated_entry_price if estimated_entry_price is not None else last["close"])
        sl, tp1, tp2, sl_msg = self.risk.compute_sl_tp(
            side=candle_sig.side,
            entry_price=entry_px,
            candle_high=float(last["high"]),
            candle_low=float(last["low"]),
            atr=float(last["atr_14"]),
        )
        if sl is None or tp1 is None or tp2 is None:
            return None, sl_msg

        # 9. Psychological round number clearance (>= 1.0R)
        rnd_ok, rnd_msg = passes_round_number_filter(
            entry_price=entry_px,
            stop_loss=sl,
            side=candle_sig.side,
            step=float(self.profile["round_number_step"]),
            min_r_clearance=float(self.profile.get("round_number_min_r", 1.0)),
        )
        if not rnd_ok:
            return None, rnd_msg

        size = self.risk.calculate_position_size(entry_px, sl)
        if size <= 0:
            return None, "Calculated position size <= 0"

        return (
            TradeSignal(
                symbol=str(self.profile["symbol"]),
                profile_name=str(self.profile["name"]),
                side=candle_sig.side,
                pattern=candle_sig.pattern,
                candle_time=ts,
                entry_price=round(entry_px, 4),
                stop_loss=round(sl, 4),
                tp1=round(tp1, 4),
                tp2=round(tp2, 4),
                position_size=size,
                risk_pct=min(self.risk.risk_per_trade_pct, self.risk.max_risk_per_trade_pct),
                adx_14=float(last["adx_14"]),
                slope_deg_9=float(last["slope_deg_9"]),
                slope_deg_15=float(last["slope_deg_15"]),
                ema_9=float(last["ema_9"]),
                ema_15=float(last["ema_15"]),
                ema_200=float(last["ema_200"]),
                atr_14=float(last["atr_14"]),
            ),
            "OK",
        )
