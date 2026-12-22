"""Event-driven non-repainting backtester with spread, slippage, CSV journal, and metrics (Section 7.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from core.risk_manager import Position, RiskManager
from core.signal_engine import SignalEngine


@dataclass
class BacktestMetrics:
    total_trades: int
    wins: int
    losses: int
    breakevens: int
    win_rate_pct: float
    avg_realized_rr: float
    expectancy_r: float
    profit_factor: float
    max_drawdown_pct: float
    starting_equity: float
    ending_equity: float
    net_return_pct: float
    acceptance_passed: bool
    gate_notes: list[str]


def run_backtest(
    df_raw: pd.DataFrame,
    profile: dict[str, Any],
    initial_equity: float = 10000.0,
    corr_df_raw: Optional[pd.DataFrame] = None,
    journal_path: Optional[Path] = Path("out/backtest_journal.csv"),
) -> tuple[BacktestMetrics, pd.DataFrame]:
    """
    Simulate strictly bar-by-bar:
    - Indicator & signal evaluation happens strictly on closed slice df.iloc[:t] (last bar t-1).
    - Orders fill at bar t open + realistic spread/slippage.
    """
    risk = RiskManager(
        account_equity=initial_equity,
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
    engine = SignalEngine(profile=profile, risk_manager=risk)
    df = engine.prepare_dataframe(df_raw)
    corr_df = engine.prepare_dataframe(corr_df_raw) if corr_df_raw is not None else None

    spread = float(profile.get("spread", 0.30))
    slippage = float(profile.get("slippage", 0.05))
    point_value = float(profile.get("point_value", 1.0))

    warmup = max(int(profile.get("warmup_candles", 260)), 210)
    pos: Optional[Position] = None
    trades_log: list[dict[str, Any]] = []
    equity_curve: list[float] = [initial_equity]
    peak_equity = initial_equity
    max_dd = 0.0

    current_trade_meta: dict[str, Any] = {}

    for t in range(warmup, len(df)):
        bar_t = df.iloc[t]
        ts_t = bar_t["datetime"]
        if isinstance(ts_t, pd.Timestamp):
            ts_t = ts_t.to_pydatetime()

        risk.on_new_bar_timestamp(ts_t)

        # 1. Manage open position on bar_t
        if pos is not None:
            events = risk.manage_open_position(
                pos=pos,
                bar_open=float(bar_t["open"]),
                bar_high=float(bar_t["high"]),
                bar_low=float(bar_t["low"]),
                bar_close=float(bar_t["close"]),
                ema_15=float(bar_t["ema_15"]),
            )
            for reason, fill_px, qty in events:
                if pos.side == "BUY":
                    adj_exit = fill_px - slippage
                    pnl = (adj_exit - pos.entry_price) * qty * point_value
                else:
                    adj_exit = fill_px + slippage
                    pnl = (pos.entry_price - adj_exit) * qty * point_value
                pos.realized_pnl += pnl

            if pos.remaining_size <= 0:
                risk.register_trade_close(pos.realized_pnl)
                initial_risk_dollars = max(pos.risk_distance * pos.size * point_value, 1e-9)
                r_mult = pos.realized_pnl / initial_risk_dollars
                trades_log.append(
                    {
                        **current_trade_meta,
                        "exit_time": ts_t.isoformat(),
                        "exit_reason": events[-1][0] if events else "CLOSED",
                        "exit_price": round(events[-1][1], 4) if events else float(bar_t["close"]),
                        "pnl": round(pos.realized_pnl, 2),
                        "r_multiple": round(r_mult, 3),
                        "equity_after": round(risk.account_equity, 2),
                    }
                )
                pos = None
                current_trade_meta = {}

        # Update equity drawdown curve
        equity_curve.append(risk.account_equity)
        if risk.account_equity > peak_equity:
            peak_equity = risk.account_equity
        dd = (peak_equity - risk.account_equity) / max(peak_equity, 1e-9)
        if dd > max_dd:
            max_dd = dd

        # 2. Evaluate strictly closed slice [:t] (last closed bar = t - 1) and fill at bar t open
        if pos is None:
            slice_closed = df.iloc[:t]
            corr_slice = corr_df.iloc[:t] if corr_df is not None else None
            next_open = float(bar_t["open"])
            est_fill = next_open + spread + slippage

            sig, _ = engine.evaluate_closed_slice(
                slice_closed,
                estimated_entry_price=est_fill,
                corr_df_closed=corr_slice,
            )
            if sig is not None:
                # Re-compute actual fill with direction-aware spread+slippage
                actual_fill = (
                    next_open + spread + slippage
                    if sig.side == "BUY"
                    else next_open - spread - slippage
                )
                trig_bar = slice_closed.iloc[-1]
                sl, tp1, tp2, sl_msg = risk.compute_sl_tp(
                    side=sig.side,
                    entry_price=actual_fill,
                    candle_high=float(trig_bar["high"]),
                    candle_low=float(trig_bar["low"]),
                    atr=float(trig_bar["atr_14"]),
                )
                if sl is not None and tp1 is not None and tp2 is not None:
                    size = risk.calculate_position_size(actual_fill, sl)
                    if size > 0:
                        risk.register_trade_open()
                        pos = Position(
                            side=sig.side,
                            entry_price=actual_fill,
                            initial_sl=sl,
                            current_sl=sl,
                            tp1=tp1,
                            tp2=tp2,
                            size=size,
                            remaining_size=size,
                            entry_time=ts_t,
                            risk_distance=abs(actual_fill - sl),
                        )
                        current_trade_meta = {
                            "entry_time": ts_t.isoformat(),
                            "signal_candle_time": sig.candle_time.isoformat(),
                            "side": sig.side,
                            "pattern": sig.pattern,
                            "entry_price": round(actual_fill, 4),
                            "stop_loss": round(sl, 4),
                            "tp1": round(tp1, 4),
                            "tp2": round(tp2, 4),
                            "size": size,
                            "adx_14": round(sig.adx_14, 2),
                            "slope_deg_9": round(sig.slope_deg_9, 2),
                        }

    journal_df = pd.DataFrame(trades_log)
    if journal_path is not None:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        journal_df.to_csv(journal_path, index=False)

    total = len(journal_df)
    if total == 0:
        metrics = BacktestMetrics(
            total_trades=0,
            wins=0,
            losses=0,
            breakevens=0,
            win_rate_pct=0.0,
            avg_realized_rr=0.0,
            expectancy_r=0.0,
            profit_factor=0.0,
            max_drawdown_pct=round(max_dd * 100.0, 2),
            starting_equity=initial_equity,
            ending_equity=round(risk.account_equity, 2),
            net_return_pct=round(((risk.account_equity - initial_equity) / initial_equity) * 100.0, 2),
            acceptance_passed=False,
            gate_notes=["No trades executed."],
        )
        return metrics, journal_df

    wins_df = journal_df[journal_df["pnl"] > 0]
    losses_df = journal_df[journal_df["pnl"] < 0]
    be_df = journal_df[journal_df["pnl"] == 0]

    wins = len(wins_df)
    losses = len(losses_df)
    breakevens = len(be_df)
    win_rate = (wins / total) * 100.0

    avg_win_r = float(wins_df["r_multiple"].mean()) if wins > 0 else 0.0
    avg_loss_r = abs(float(losses_df["r_multiple"].mean())) if losses > 0 else 1.0
    avg_realized_rr = avg_win_r / max(avg_loss_r, 1e-9)
    expectancy_r = float(journal_df["r_multiple"].mean())

    gross_profit = float(wins_df["pnl"].sum()) if wins > 0 else 0.0
    gross_loss = abs(float(losses_df["pnl"].sum())) if losses > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    notes = []
    if total < 100:
        notes.append(f"Trades {total} < 100 minimum sample size")
    if not (45.0 <= win_rate <= 65.0):
        notes.append(f"Win rate {win_rate:.1f}% outside 45%-65%")
    if avg_realized_rr < 2.0:
        notes.append(f"Avg Realized R:R {avg_realized_rr:.2f} < 2.0")
    if expectancy_r <= 0.35:
        notes.append(f"Expectancy {expectancy_r:.2f}R <= +0.35R")
    if profit_factor < 1.6:
        notes.append(f"Profit Factor {profit_factor:.2f} < 1.6")
    if (max_dd * 100.0) > 10.0:
        notes.append(f"Max Drawdown {max_dd*100:.2f}% > 10%")

    metrics = BacktestMetrics(
        total_trades=total,
        wins=wins,
        losses=losses,
        breakevens=breakevens,
        win_rate_pct=round(win_rate, 2),
        avg_realized_rr=round(avg_realized_rr, 2),
        expectancy_r=round(expectancy_r, 3),
        profit_factor=round(profit_factor, 2),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        starting_equity=initial_equity,
        ending_equity=round(risk.account_equity, 2),
        net_return_pct=round(((risk.account_equity - initial_equity) / initial_equity) * 100.0, 2),
        acceptance_passed=(len(notes) == 0),
        gate_notes=notes if notes else ["ALL ACCEPTANCE GATES PASSED"],
    )
    return metrics, journal_df
