"""Risk management, position sizing, breakeven trail, 5-candle profit lock, and circuit breakers (Section 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal, Optional


Side = Literal["BUY", "SELL"]


@dataclass
class Position:
    side: Side
    entry_price: float
    initial_sl: float
    current_sl: float
    tp1: float
    tp2: float
    size: float
    remaining_size: float
    entry_time: datetime
    risk_distance: float
    moved_to_be: bool = False
    tp1_hit: bool = False
    favorable_streak: int = 0
    realized_pnl: float = 0.0
    pyramided: bool = False


@dataclass
class RiskManager:
    account_equity: float
    risk_per_trade_pct: float = 0.01
    max_risk_per_trade_pct: float = 0.02
    daily_max_loss_pct: float = 0.02
    daily_max_trades: int = 2
    max_consecutive_losses: int = 2
    weekly_max_drawdown_pct: float = 0.06
    sl_min_atr_mult: float = 0.25
    sl_max_atr_mult: float = 2.5
    sl_buffer: float = 0.15
    spread: float = 0.30
    point_value: float = 1.0
    be_trigger_r: float = 1.0
    rr_tp1: float = 2.0
    rr_tp2: float = 3.0
    tp1_close_pct: float = 0.5

    # State tracking
    day_start_equity: float = field(init=False)
    week_peak_equity: float = field(init=False)
    current_day: Optional[date] = None
    current_week: Optional[tuple[int, int]] = None
    trades_today: int = 0
    consecutive_losses: int = 0
    halted_until_next_day: bool = False
    weekly_paused: bool = False

    def __post_init__(self) -> None:
        self.day_start_equity = self.account_equity
        self.week_peak_equity = self.account_equity

    def on_new_bar_timestamp(self, ts: datetime) -> None:
        """Reset daily/weekly counters on calendar boundaries."""
        d = ts.date()
        iso = ts.isocalendar()
        wk = (iso.year, iso.week)
        if self.current_day != d:
            self.current_day = d
            self.day_start_equity = self.account_equity
            self.trades_today = 0
            self.halted_until_next_day = False
            self.consecutive_losses = 0
        if self.current_week != wk:
            self.current_week = wk
            self.week_peak_equity = self.account_equity
            self.weekly_paused = False

    def can_open_trade(self) -> tuple[bool, str]:
        """Enforce all hard circuit breakers before allowing a new trade."""
        if self.weekly_paused:
            return False, "Weekly max drawdown circuit breaker active"
        if self.halted_until_next_day:
            return False, "Daily max loss / consecutive loss cooldown active"
        if self.trades_today >= self.daily_max_trades:
            return False, f"Daily max trades reached ({self.daily_max_trades})"

        daily_loss = (self.day_start_equity - self.account_equity) / max(self.day_start_equity, 1e-9)
        if daily_loss >= self.daily_max_loss_pct:
            self.halted_until_next_day = True
            return False, f"Daily max loss breached ({daily_loss:.2%})"

        weekly_dd = (self.week_peak_equity - self.account_equity) / max(self.week_peak_equity, 1e-9)
        if weekly_dd >= self.weekly_max_drawdown_pct:
            self.weekly_paused = True
            return False, f"Weekly max drawdown breached ({weekly_dd:.2%})"

        return True, "OK"

    def compute_sl_tp(
        self,
        side: Side,
        entry_price: float,
        candle_high: float,
        candle_low: float,
        atr: float,
    ) -> tuple[Optional[float], Optional[float], Optional[float], str]:
        """Compute initial hard SL, TP1, and TP2 while enforcing ATR bounds."""
        if atr <= 0:
            return None, None, None, "Invalid ATR"

        if side == "BUY":
            sl = candle_low - self.sl_buffer
            risk_dist = entry_price - sl
            tp1 = entry_price + self.rr_tp1 * risk_dist
            tp2 = entry_price + self.rr_tp2 * risk_dist
        else:
            sl = candle_high + self.sl_buffer
            risk_dist = sl - entry_price
            tp1 = entry_price - self.rr_tp1 * risk_dist
            tp2 = entry_price - self.rr_tp2 * risk_dist

        if risk_dist <= 0:
            return None, None, None, "Non-positive stop distance"

        if risk_dist < self.sl_min_atr_mult * atr:
            return None, None, None, f"SL distance {risk_dist:.2f} < {self.sl_min_atr_mult}*ATR"
        if risk_dist > self.sl_max_atr_mult * atr:
            return None, None, None, f"SL distance {risk_dist:.2f} > {self.sl_max_atr_mult}*ATR"

        return sl, tp1, tp2, "OK"

    def calculate_position_size(self, entry_price: float, stop_loss: float) -> float:
        """Position Size = (Account Equity * RiskPct) / (|Entry - SL| * Point Value)."""
        risk_pct = min(self.risk_per_trade_pct, self.max_risk_per_trade_pct, 0.02)
        risk_dist = abs(entry_price - stop_loss)
        if risk_dist <= 0 or self.point_value <= 0:
            return 0.0
        size = (self.account_equity * risk_pct) / (risk_dist * self.point_value)
        return round(max(size, 0.0), 4)

    def register_trade_open(self) -> None:
        self.trades_today += 1

    def register_trade_close(self, net_pnl: float) -> None:
        self.account_equity += net_pnl
        if self.account_equity > self.week_peak_equity:
            self.week_peak_equity = self.account_equity

        if net_pnl < 0:
            self.consecutive_losses += 1
        elif net_pnl > 0:
            self.consecutive_losses = 0

        if self.consecutive_losses >= self.max_consecutive_losses:
            self.halted_until_next_day = True

        daily_loss = (self.day_start_equity - self.account_equity) / max(self.day_start_equity, 1e-9)
        if daily_loss >= self.daily_max_loss_pct:
            self.halted_until_next_day = True

        weekly_dd = (self.week_peak_equity - self.account_equity) / max(self.week_peak_equity, 1e-9)
        if weekly_dd >= self.weekly_max_drawdown_pct:
            self.weekly_paused = True

    def manage_open_position(
        self,
        pos: Position,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        ema_15: float,
    ) -> list[tuple[str, float, float]]:
        """
        Evaluate exit and management rules on a closed bar in deterministic order:
        1. Hard Stop Loss hit
        2. TP1 partial take profit
        3. TP2 runner target
        4. Breakeven (Cost) trail at +1.0R
        5. Close-based EMA_15 invalidation
        6. 5-Candle Profit Lock (5 consecutive favorable candles at >= 1.5R)
        Returns list of (reason, fill_price, closed_qty).
        """
        events: list[tuple[str, float, float]] = []
        r_dist = pos.risk_distance

        if pos.side == "BUY":
            # Worst-case first: SL check
            if bar_low <= pos.current_sl:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                reason = "BREAKEVEN_SL" if pos.moved_to_be else "HARD_SL"
                events.append((reason, pos.current_sl, qty))
                return events

            # TP1 partial check
            if not pos.tp1_hit and bar_high >= pos.tp1:
                pos.tp1_hit = True
                close_qty = round(pos.size * self.tp1_close_pct, 4)
                close_qty = min(close_qty, pos.remaining_size)
                pos.remaining_size = round(pos.remaining_size - close_qty, 4)
                events.append(("TP1", pos.tp1, close_qty))
                if pos.remaining_size <= 0:
                    return events

            # TP2 full exit
            if bar_high >= pos.tp2 and pos.remaining_size > 0:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                events.append(("TP2", pos.tp2, qty))
                return events

            # Breakeven trail at +1.0R
            if not pos.moved_to_be and bar_high >= (pos.entry_price + self.be_trigger_r * r_dist):
                pos.current_sl = pos.entry_price + self.spread
                pos.moved_to_be = True

            # Close-based EMA 15 invalidation
            if bar_close < ema_15 and pos.remaining_size > 0:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                events.append(("EMA15_INVALIDATION", bar_close, qty))
                return events

            # 5-candle profit lock (>= 1.5R)
            if bar_close > bar_open:
                pos.favorable_streak += 1
            else:
                pos.favorable_streak = 0
            unrealized_r = (bar_close - pos.entry_price) / max(r_dist, 1e-9)
            if pos.favorable_streak >= 5 and unrealized_r >= 1.5 and pos.remaining_size > 0:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                events.append(("FIVE_CANDLE_PROFIT_LOCK", bar_close, qty))
                return events

        else:  # SELL
            if bar_high >= pos.current_sl:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                reason = "BREAKEVEN_SL" if pos.moved_to_be else "HARD_SL"
                events.append((reason, pos.current_sl, qty))
                return events

            if not pos.tp1_hit and bar_low <= pos.tp1:
                pos.tp1_hit = True
                close_qty = round(pos.size * self.tp1_close_pct, 4)
                close_qty = min(close_qty, pos.remaining_size)
                pos.remaining_size = round(pos.remaining_size - close_qty, 4)
                events.append(("TP1", pos.tp1, close_qty))
                if pos.remaining_size <= 0:
                    return events

            if bar_low <= pos.tp2 and pos.remaining_size > 0:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                events.append(("TP2", pos.tp2, qty))
                return events

            if not pos.moved_to_be and bar_low <= (pos.entry_price - self.be_trigger_r * r_dist):
                pos.current_sl = pos.entry_price - self.spread
                pos.moved_to_be = True

            if bar_close > ema_15 and pos.remaining_size > 0:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                events.append(("EMA15_INVALIDATION", bar_close, qty))
                return events

            if bar_close < bar_open:
                pos.favorable_streak += 1
            else:
                pos.favorable_streak = 0
            unrealized_r = (pos.entry_price - bar_close) / max(r_dist, 1e-9)
            if pos.favorable_streak >= 5 and unrealized_r >= 1.5 and pos.remaining_size > 0:
                qty = pos.remaining_size
                pos.remaining_size = 0.0
                events.append(("FIVE_CANDLE_PROFIT_LOCK", bar_close, qty))
                return events

        return events
