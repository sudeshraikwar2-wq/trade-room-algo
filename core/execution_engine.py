"""Execution Engine coordinating backtest, paper, alert, and live (guarded) modes."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from backtest.backtester import run_backtest
from core.data_feed import (
    DataFeedError,
    fetch_twelvedata_ohlcv,
    generate_sample_xauusd_data,
    load_csv_ohlcv,
)
from core.risk_manager import RiskManager
from core.signal_engine import SignalEngine, detect_ema_crossover_alert
from notify.telegram_bot import (
    format_crossover_html,
    format_signal_html,
    send_crossover_alert,
    send_signal_alert,
    send_telegram_message,
)


def load_profile(profile_name: Optional[str] = None, config_path: Path = Path("config/profiles.json")) -> dict[str, Any]:
    """Load asset strategy parameters from config/profiles.json."""
    profiles = json.loads(config_path.read_text(encoding="utf-8"))
    key = (profile_name or os.getenv("ACTIVE_PROFILE") or "XAUUSD_5M_USER_PROFILE").strip()
    if key not in profiles:
        raise ValueError(f"Unknown profile '{key}'. Available: {', '.join(profiles.keys())}")
    return profiles[key]


def run_crossover_alert_cycle(profile: dict[str, Any]) -> int:
    """
    Pure 9/15 EMA crossover + ADX trending alert mode (zero repainting on df.iloc[-2]).
    Sends Telegram notification ONLY on crossover while ADX(14) >= adx_min.
    Uses 1 API call per scan (no BUY/SELL entry, SL, TP, or sizing).
    """
    interval = profile["timeframes"]["mtf"]
    warmup = max(int(profile.get("warmup_candles", 260)), 120)
    adx_min = float(profile.get("adx_min", 20.0))

    df_raw = fetch_twelvedata_ohlcv(
        symbol=profile["symbol"],
        interval=interval,
        outputsize=warmup,
    )
    if len(df_raw) < 30:
        print("Insufficient candles returned from feed.")
        return 1

    risk = RiskManager(account_equity=float(profile.get("default_equity", 500.0)))
    engine = SignalEngine(profile=profile, risk_manager=risk)
    df_ind = engine.prepare_dataframe(df_raw)

    # Zero repainting: drop live forming bar (iloc[-1]) so iloc[-2] becomes the last closed bar
    df_closed = df_ind.iloc[:-1].copy()
    lookback = max(int(os.getenv("CROSSOVER_LOOKBACK", "1")), 1)
    # Check latest closed bar (or last N closed bars on cloud cron with jitter)
    sent_any = False
    for offset in range(lookback - 1, -1, -1):
        end_idx = len(df_closed) - offset
        if end_idx < 20:
            continue
        sub = df_closed.iloc[:end_idx]
        last_ts = sub.iloc[-1]["datetime"]
        if isinstance(last_ts, pd.Timestamp):
            last_ts = last_ts.to_pydatetime()

        alert, reason = detect_ema_crossover_alert(
            df_closed=sub,
            symbol=str(profile["symbol"]),
            timeframe=interval,
            adx_min=adx_min,
        )
        if alert is None:
            if offset == 0:
                print(f"[{last_ts.isoformat()}] {reason}")
            continue

        sent = send_crossover_alert(alert)
        if sent:
            sent_any = True
            print(f"[{last_ts.isoformat()}] Crossover alert sent:\n{format_crossover_html(alert)}")
        elif offset == 0:
            print(f"[{last_ts.isoformat()}] Duplicate crossover candle suppressed for {alert.symbol}.")
    if sent_any:
        return 0
    return 0


def run_alert_cycle(
    profile: dict[str, Any],
    test_mode: bool = False,
    equity: float = 500.0,
) -> int:
    """
    Fetch latest closed candles from Twelve Data (strictly evaluating df.iloc[:-1] -> iloc[-2] closed bar)
    and dispatch Telegram HTML alert once per candle timestamp.
    """
    if test_mode:
        test_msg = (
            "🔔 <b>XAU/USD — 9/15 EMA CROSSOVER + ADX SCANNER READY</b>\n"
            f"<b>Asset:</b> {profile['symbol']} ({profile['timeframes']['mtf']})\n"
            f"<b>Condition:</b> 9/15 EMA Crossover AND ADX(14) ≥ {float(profile['adx_min']):.1f}\n"
            "<b>Status:</b> Telegram connection verified (no trade entry alerts)."
        )
        send_telegram_message(test_msg)
        print("Telegram test message sent successfully.")
        return 0

    if profile.get("alert_mode") == "ema_crossover_adx":
        return run_crossover_alert_cycle(profile)

    interval = profile["timeframes"]["mtf"]
    warmup = int(profile.get("warmup_candles", 260))

    df_raw = fetch_twelvedata_ohlcv(
        symbol=profile["symbol"],
        interval=interval,
        outputsize=warmup,
    )

    corr_df_raw: Optional[pd.DataFrame] = None
    corr_sign = int(profile.get("correlation_sign", -1))
    corr_sym = profile.get("correlated_symbol")
    if corr_sym:
        try:
            corr_df_raw = fetch_twelvedata_ohlcv(
                symbol=corr_sym,
                interval=interval,
                outputsize=30,
            )
        except DataFeedError as exc:
            print(f"[WARN] Correlated symbol {corr_sym} skipped: {exc}")
            fb_sym = profile.get("fallback_correlated_symbol")
            if fb_sym:
                try:
                    corr_df_raw = fetch_twelvedata_ohlcv(
                        symbol=fb_sym,
                        interval=interval,
                        outputsize=30,
                    )
                    corr_sign = int(profile.get("fallback_correlation_sign", -1))
                    print(f"[INFO] Using fallback correlated symbol: {fb_sym} (sign={corr_sign})")
                except DataFeedError as fb_exc:
                    print(f"[WARN] Fallback correlated symbol {fb_sym} skipped: {fb_exc}")
    eval_profile = {**profile, "correlation_sign": corr_sign}

    risk = RiskManager(
        account_equity=equity,
        risk_per_trade_pct=float(profile["risk_per_trade_pct"]),
        max_risk_per_trade_pct=float(profile["max_risk_per_trade_pct"]),
        daily_max_loss_pct=float(profile["daily_max_loss_pct"]),
        daily_max_trades=int(profile["daily_max_trades"]),
        max_consecutive_losses=int(profile["max_consecutive_losses"]),
        weekly_max_drawdown_pct=float(profile["weekly_max_drawdown_pct"]),
        sl_min_atr_mult=float(profile["sl_min_atr_mult"]),
        sl_max_atr_mult=float(profile["sl_max_atr_mult"]),
        sl_buffer=float(profile["sl_buffer"]),
        spread=float(profile["spread"]),
        point_value=float(profile["point_value"]),
        be_trigger_r=float(profile["be_trigger_r"]),
        rr_tp1=float(profile["rr_tp1"]),
        rr_tp2=float(profile["rr_tp2"]),
        tp1_close_pct=float(profile["tp1_close_pct"]),
    )
    engine = SignalEngine(profile=eval_profile, risk_manager=risk)

    # Zero repainting: drop the live forming bar (iloc[-1]) so iloc[-2] becomes the last closed bar
    if len(df_raw) < 220:
        print("Insufficient candles returned from feed.")
        return 1

    df_ind = engine.prepare_dataframe(df_raw)
    df_closed = df_ind.iloc[:-1].copy()
    corr_closed = engine.prepare_dataframe(corr_df_raw).iloc[:-1].copy() if corr_df_raw is not None else None

    ts = df_closed.iloc[-1]["datetime"]
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    risk.on_new_bar_timestamp(ts)

    sig, reason = engine.evaluate_closed_slice(
        df_closed,
        corr_df_closed=corr_closed,
    )
    if sig is None:
        print(f"[{ts.isoformat()}] No signal: {reason}")
        return 0

    sent = send_signal_alert(sig)
    if sent:
        print(f"[{ts.isoformat()}] Alert sent:\n{format_signal_html(sig)}")
    else:
        print(f"[{ts.isoformat()}] Duplicate candle suppressed for {sig.symbol}.")
    return 0


def run_paper_mode(
    profile: dict[str, Any],
    csv_path: Optional[str] = None,
    equity: float = 500.0,
) -> int:
    """Run simulated paper trading with full trailing SL, 5-candle lock, and daily kill-switches."""
    df_raw = load_csv_ohlcv(csv_path) if csv_path else generate_sample_xauusd_data(num_bars=1500, seed=99)
    metrics, journal = run_backtest(
        df_raw=df_raw,
        profile=profile,
        initial_equity=equity,
        journal_path=Path("out/paper_journal.csv"),
    )
    print(f"=== PAPER MODE SUMMARY ({profile['name']}) ===")
    print(f"Trades: {metrics.total_trades} | WinRate: {metrics.win_rate_pct}% | Ending Equity: ${metrics.ending_equity}")
    print(f"Journal saved to out/paper_journal.csv ({len(journal)} rows)")
    return 0


def run_backtest_mode(
    profile: dict[str, Any],
    csv_path: Optional[str] = None,
    equity: float = 500.0,
) -> int:
    """Run full historical backtest with spread + slippage and print acceptance gate report."""
    df_raw = load_csv_ohlcv(csv_path) if csv_path else generate_sample_xauusd_data(num_bars=6000, seed=42)
    metrics, _ = run_backtest(
        df_raw=df_raw,
        profile=profile,
        initial_equity=equity,
        journal_path=Path("out/backtest_journal.csv"),
    )
    print(f"=== BACKTEST REPORT ({profile['name']}) ===")
    print(f"Total Trades      : {metrics.total_trades} (W={metrics.wins}, L={metrics.losses}, BE={metrics.breakevens})")
    print(f"Win Rate          : {metrics.win_rate_pct}%")
    print(f"Avg Realized R:R  : 1:{metrics.avg_realized_rr}")
    print(f"Expectancy        : {metrics.expectancy_r:+.3f}R / trade")
    print(f"Profit Factor     : {metrics.profit_factor}")
    print(f"Max Drawdown      : {metrics.max_drawdown_pct}%")
    print(f"Equity            : ${metrics.starting_equity:.2f} -> ${metrics.ending_equity:.2f} ({metrics.net_return_pct:+.2f}%)")
    print(f"Acceptance Gates  : {'PASSED' if metrics.acceptance_passed else 'REVIEW'} -> {'; '.join(metrics.gate_notes)}")
    print("Trade Journal     : out/backtest_journal.csv")
    return 0


def run_live_mode(profile: dict[str, Any]) -> int:
    """Placeholder broker execution adapter guarded by 100-trade backtest acceptance check."""
    print(
        f"[LIVE MODE GUARDED] Profile={profile['name']}.\n"
        "No live broker credentials are attached yet. Complete API keys in .env, verify >=100 backtest trades, "
        "and wire your broker order adapter inside core/execution_engine.py before enabling live execution."
    )
    return 1
