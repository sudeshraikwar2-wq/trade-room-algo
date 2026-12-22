"""Comprehensive pytest suite verifying every rule, filter, math formula, and guardrail."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from backtest.backtester import run_backtest
from core.candle_patterns import (
    detect_entry_candle,
    has_five_candle_exhaustion,
    is_neutral_doji,
)
from core.data_feed import generate_sample_xauusd_data
from core.execution_engine import load_profile
from core.indicators import add_indicators, check_trend_regime
from core.market_filters import (
    passes_correlation_filter,
    passes_overlap_chop_filter,
    passes_round_number_filter,
    passes_session_filter,
)
from core.risk_manager import Position, RiskManager
from core.signal_engine import SignalEngine, detect_ema_crossover_alert
from notify.telegram_bot import (
    format_crossover_html,
    is_duplicate_candle,
    mark_candle_alerted,
    send_crossover_alert,
)

IST = ZoneInfo("Asia/Kolkata")


def _make_df(rows: list[dict], start: datetime | None = None) -> pd.DataFrame:
    base = start or datetime(2026, 2, 10, 14, 0, tzinfo=IST)
    records = []
    for idx, r in enumerate(rows):
        records.append(
            {
                "datetime": base + timedelta(minutes=5 * idx),
                "open": r["open"],
                "high": r["high"],
                "low": r["low"],
                "close": r["close"],
                "volume": 500.0,
                "ema_9": r.get("ema_9", r["close"]),
                "ema_15": r.get("ema_15", r["close"]),
                "ema_200": r.get("ema_200", r["close"] - 20.0),
                "atr_14": r.get("atr_14", 2.0),
                "adx_14": r.get("adx_14", 28.0),
                "slope_deg_9": r.get("slope_deg_9", 38.0),
                "slope_deg_15": r.get("slope_deg_15", 25.0),
                "avg_body_10": r.get("avg_body_10", 1.0),
            }
        )
    return pd.DataFrame(records)


def test_pin_bar_hammer_and_shooting_star() -> None:
    # BUY Hammer touching EMA 9/15 zone
    df_buy = _make_df(
        [
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "ema_9": 100.5, "ema_15": 100.0},
            {"open": 100.6, "high": 101.1, "low": 97.5, "close": 101.0, "ema_9": 100.4, "ema_15": 99.9},
        ]
    )
    sig_buy = detect_entry_candle(df_buy, allow_buy=True, allow_sell=False)
    assert sig_buy is not None
    assert sig_buy.pattern == "PIN_BAR_HAMMER"
    assert sig_buy.side == "BUY"

    # SELL Shooting Star touching EMA 9/15 zone
    df_sell = _make_df(
        [
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 99.5, "ema_9": 99.5, "ema_15": 100.0},
            {"open": 99.4, "high": 102.5, "low": 98.9, "close": 99.0, "ema_9": 99.6, "ema_15": 100.1},
        ]
    )
    sig_sell = detect_entry_candle(df_sell, allow_buy=False, allow_sell=True)
    assert sig_sell is not None
    assert sig_sell.pattern == "PIN_BAR_SHOOTING_STAR"
    assert sig_sell.side == "SELL"


def test_full_body_engulfing_buy_and_sell() -> None:
    df_buy = _make_df(
        [
            {"open": 101.0, "high": 101.2, "low": 99.8, "close": 100.0, "ema_9": 100.8, "ema_15": 100.2},
            {"open": 99.9, "high": 102.3, "low": 99.7, "close": 102.1, "ema_9": 101.0, "ema_15": 100.3},
        ]
    )
    sig_buy = detect_entry_candle(df_buy, allow_buy=True, allow_sell=False)
    assert sig_buy is not None
    assert sig_buy.pattern == "FULL_BODY_ENGULFING"
    assert sig_buy.side == "BUY"

    df_sell = _make_df(
        [
            {"open": 100.0, "high": 101.2, "low": 99.8, "close": 101.0, "ema_9": 100.2, "ema_15": 100.8},
            {"open": 101.1, "high": 101.3, "low": 98.7, "close": 98.9, "ema_9": 100.0, "ema_15": 100.7},
        ]
    )
    sig_sell = detect_entry_candle(df_sell, allow_buy=False, allow_sell=True)
    assert sig_sell is not None
    assert sig_sell.pattern == "FULL_BODY_ENGULFING"
    assert sig_sell.side == "SELL"


def test_big_bar_ema_reclaim() -> None:
    df_buy = _make_df(
        [
            {"open": 100.0, "high": 100.8, "low": 99.5, "close": 100.2},
            {
                "open": 99.8,
                "high": 102.4,
                "low": 99.0,  # large lower wick prevents engulfing wick rule; tests Big Bar Reclaim
                "close": 101.9,
                "ema_9": 100.9,
                "ema_15": 100.2,
                "avg_body_10": 1.2,
            },
        ]
    )
    sig = detect_entry_candle(df_buy, allow_buy=True, allow_sell=False)
    assert sig is not None
    assert sig.pattern == "BIG_BAR_EMA_RECLAIM"
    assert sig.side == "BUY"


def test_neutral_doji_exclusion() -> None:
    df_doji = _make_df(
        [
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 99.8},
            {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.1, "ema_9": 100.2, "ema_15": 100.0},
        ]
    )
    assert is_neutral_doji(df_doji.iloc[-1]) is True
    assert detect_entry_candle(df_doji, allow_buy=True, allow_sell=True) is None


def test_five_candle_exhaustion_rule() -> None:
    bars = [{"open": 100 + i, "high": 101 + i, "low": 99.5 + i, "close": 100.8 + i} for i in range(5)]
    df = _make_df(bars)
    assert has_five_candle_exhaustion(df, "BUY") is True
    assert has_five_candle_exhaustion(df, "SELL") is False


def test_slope_and_adx_gates() -> None:
    # Flat slope blocked
    flat_row = pd.Series(
        {
            "close": 2650.0,
            "ema_9": 2648.0,
            "ema_15": 2645.0,
            "ema_200": 2600.0,
            "adx_14": 25.0,
            "slope_deg_9": 18.0,
            "slope_deg_15": 12.0,
        }
    )
    b, s, _ = check_trend_regime(flat_row, use_ema_trend=True, adx_min=20.0, min_slope_fast=30.0, min_slope_slow=20.0)
    assert (b, s) == (False, False)

    # Low ADX blocked
    low_adx = flat_row.copy()
    low_adx["adx_14"] = 17.5
    low_adx["slope_deg_9"] = 42.0
    low_adx["slope_deg_15"] = 28.0
    b2, s2, _ = check_trend_regime(low_adx, use_ema_trend=True, adx_min=20.0, min_slope_fast=30.0, min_slope_slow=20.0)
    assert (b2, s2) == (False, False)

    # Valid steep BUY regime passes
    valid_buy = low_adx.copy()
    valid_buy["adx_14"] = 24.0
    b3, s3, _ = check_trend_regime(valid_buy, use_ema_trend=True, adx_min=20.0, min_slope_fast=30.0, min_slope_slow=20.0)
    assert (b3, s3) == (True, False)


def test_indicators_compute_cleanly() -> None:
    raw = generate_sample_xauusd_data(num_bars=300, seed=7)
    ind = add_indicators(raw)
    for col in ("ema_9", "ema_15", "ema_200", "atr_14", "adx_14", "slope_deg_9", "slope_deg_15"):
        assert col in ind.columns
        assert not ind[col].isna().any()


def test_market_filters_chop_round_session_corr() -> None:
    # Tight overlapping chop bars blocked
    chop_df = _make_df(
        [
            {"open": 100.0, "high": 100.8, "low": 99.8, "close": 100.2, "atr_14": 2.0},
            {"open": 100.2, "high": 100.9, "low": 99.9, "close": 100.1, "atr_14": 2.0},
            {"open": 100.1, "high": 100.85, "low": 99.85, "close": 100.3, "atr_14": 2.0},
            {"open": 100.3, "high": 100.9, "low": 99.9, "close": 100.2, "atr_14": 2.0},
        ]
    )
    ok_chop, _ = passes_overlap_chop_filter(chop_df)
    assert ok_chop is False

    # Round number clearance: $50 step on Gold
    ok_rnd, _ = passes_round_number_filter(entry_price=2649.0, stop_loss=2646.0, side="BUY", step=50.0, min_r_clearance=1.0)
    assert ok_rnd is False
    ok_rnd2, _ = passes_round_number_filter(entry_price=2640.0, stop_loss=2637.0, side="BUY", step=50.0, min_r_clearance=1.0)
    assert ok_rnd2 is True

    # IST sessions
    ny_time = datetime(2026, 2, 10, 18, 0, tzinfo=IST)
    asian_time = datetime(2026, 2, 10, 9, 0, tzinfo=IST)
    assert passes_session_filter(ny_time, [["12:30", "16:30"], ["17:30", "22:00"]])[0] is True
    assert passes_session_filter(asian_time, [["12:30", "16:30"], ["17:30", "22:00"]])[0] is False

    # Inverse DXY correlation blocks XAUUSD BUY when DXY surges above prior high
    dxy_surge = _make_df(
        [
            {"open": 103.0, "high": 103.2, "low": 102.9, "close": 103.1},
            {"open": 103.1, "high": 103.3, "low": 103.0, "close": 103.2},
            {"open": 103.2, "high": 103.4, "low": 103.1, "close": 103.3},
            {"open": 103.3, "high": 103.8, "low": 103.25, "close": 103.75},
        ]
    )
    assert passes_correlation_filter("BUY", dxy_surge, correlation_sign=-1)[0] is False


def test_position_sizing_and_five_bar_exit_and_be_trail() -> None:
    rm = RiskManager(account_equity=10000.0, risk_per_trade_pct=0.01, spread=0.30, point_value=1.0)
    # Risk = $100, SL dist = 4.0 -> Size = 25.0
    size = rm.calculate_position_size(entry_price=2650.0, stop_loss=2646.0)
    assert size == pytest.approx(25.0)

    pos = Position(
        side="BUY",
        entry_price=2650.0,
        initial_sl=2646.0,
        current_sl=2646.0,
        tp1=2658.0,
        tp2=2662.0,
        size=25.0,
        remaining_size=25.0,
        entry_time=datetime(2026, 2, 10, 14, 0, tzinfo=IST),
        risk_distance=4.0,
    )
    # Move >= +1.0R (2654.0) triggers BE trail to 2650.30
    ev = rm.manage_open_position(pos, bar_open=2651.0, bar_high=2654.5, bar_low=2650.5, bar_close=2653.5, ema_15=2649.0)
    assert ev == []
    assert pos.moved_to_be is True
    assert pos.current_sl == pytest.approx(2650.30)

    # 5 consecutive favorable bars while >= 1.5R (2656.0+) triggers profit lock
    pos.favorable_streak = 4
    ev2 = rm.manage_open_position(pos, bar_open=2655.0, bar_high=2657.2, bar_low=2654.8, bar_close=2657.0, ema_15=2651.0)
    assert len(ev2) == 1
    assert ev2[0][0] == "FIVE_CANDLE_PROFIT_LOCK"
    assert pos.remaining_size == 0.0


def test_daily_loss_kill_switch_and_duplicate_alert_lock(tmp_path: Path) -> None:
    rm = RiskManager(account_equity=10000.0, daily_max_loss_pct=0.02, daily_max_trades=2, max_consecutive_losses=2)
    day1 = datetime(2026, 2, 10, 14, 0, tzinfo=IST)
    rm.on_new_bar_timestamp(day1)
    assert rm.can_open_trade()[0] is True

    # Two losses totaling -2.0% ($200)
    rm.register_trade_open()
    rm.register_trade_close(-100.0)
    rm.register_trade_open()
    rm.register_trade_close(-100.0)
    can, msg = rm.can_open_trade()
    assert can is False
    assert "cooldown" in msg.lower() or "loss" in msg.lower() or "max" in msg.lower()

    # Next day resets daily kill-switch
    day2 = datetime(2026, 2, 11, 14, 0, tzinfo=IST)
    rm.on_new_bar_timestamp(day2)
    assert rm.can_open_trade()[0] is True

    # Duplicate candle state lock
    state_file = tmp_path / "alert_state.json"
    t0 = datetime(2026, 2, 10, 14, 5, tzinfo=IST)
    assert is_duplicate_candle("XAU/USD", t0, state_path=state_file) is False
    mark_candle_alerted("XAU/USD", t0, state_path=state_file)
    assert is_duplicate_candle("XAU/USD", t0, state_path=state_file) is True


def test_backtester_and_profile_switching(tmp_path: Path) -> None:
    p_xau = load_profile("XAUUSD_5M_USER_PROFILE")
    p_ind = load_profile("INDIAN_INDICES_TTR_PROFILE")
    assert p_xau["symbol"] == "XAU/USD"
    assert p_ind["symbol"] == "NIFTY50"

    df = generate_sample_xauusd_data(num_bars=900, seed=42)
    metrics, journal = run_backtest(
        df,
        profile=p_xau,
        initial_equity=10000.0,
        journal_path=tmp_path / "bt.csv",
    )
    assert (tmp_path / "bt.csv").exists()
    assert metrics.starting_equity == 10000.0
    assert isinstance(journal, pd.DataFrame)


def test_ema_crossover_adx_alert_only_no_trade_entries(tmp_path: Path) -> None:
    # Build 20 bars where bar -2 has EMA9 <= EMA15 and bar -1 crosses ABOVE with ADX >= 20
    rows_bull = [{"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "ema_9": 99.8, "ema_15": 100.0, "adx_14": 24.5}] * 19
    rows_bull.append({"open": 100.0, "high": 101.5, "low": 99.8, "close": 101.2, "ema_9": 100.3, "ema_15": 100.1, "adx_14": 24.5})
    df_bull = _make_df(rows_bull)
    df_bull["plus_di"] = 27.0
    df_bull["minus_di"] = 14.0

    alert, msg = detect_ema_crossover_alert(df_bull, symbol="XAU/USD", timeframe="5min", adx_min=20.0)
    assert alert is not None and msg == "OK"
    assert alert.direction == "BULLISH"

    html = format_crossover_html(alert)
    for forbidden in ("BUY", "SELL", "Entry:", "Hard SL", "TP1", "TP2", "Position Size"):
        assert forbidden not in html

    # Bearish cross with ADX >= 20
    rows_bear = [{"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "ema_9": 100.2, "ema_15": 100.0, "adx_14": 22.0}] * 19
    rows_bear.append({"open": 100.0, "high": 100.2, "low": 98.5, "close": 98.8, "ema_9": 99.8, "ema_15": 100.0, "adx_14": 22.0})
    df_bear = _make_df(rows_bear)
    df_bear["plus_di"] = 12.0
    df_bear["minus_di"] = 29.0
    alert_bear, _ = detect_ema_crossover_alert(df_bear, symbol="XAU/USD", timeframe="5min", adx_min=20.0)
    assert alert_bear is not None and alert_bear.direction == "BEARISH"

    # Crossover blocked when ADX < 20 (sideways)
    rows_weak = [dict(r) for r in rows_bull]
    rows_weak[-1]["adx_14"] = 16.5
    alert_weak, reason = detect_ema_crossover_alert(_make_df(rows_weak), symbol="XAU/USD", adx_min=20.0)
    assert alert_weak is None and "not trending" in reason.lower()

    # Non-crossover blocked even when ADX >= 20
    rows_nocross = [{"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "ema_9": 100.4, "ema_15": 100.0, "adx_14": 30.0}] * 20
    alert_nc, reason_nc = detect_ema_crossover_alert(_make_df(rows_nocross), symbol="XAU/USD", adx_min=20.0)
    assert alert_nc is None and "no 9/15 ema crossover" in reason_nc.lower()

    # Duplicate-candle lock works cleanly
    state_file = tmp_path / "cross_state.json"
    assert send_crossover_alert(alert, state_path=state_file, dry_run=True) is True
    assert send_crossover_alert(alert, state_path=state_file, dry_run=True) is False
