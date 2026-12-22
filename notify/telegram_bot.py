"""Telegram alert formatter and duplicate-candle state lock (Section 6.2 & 7.1)."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from core.signal_engine import CrossoverAlert, TradeSignal

DEFAULT_STATE_PATH = Path("state/alert_state.json")


class TelegramError(RuntimeError):
    """Raised when Telegram configuration or API request fails."""


def _load_state(state_path: Path) -> dict:
    if not state_path.exists():
        return {"last_alert_candle": {}}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {"last_alert_candle": {}}


def _save_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def is_duplicate_candle(
    symbol: str,
    candle_time: datetime,
    state_path: Path = DEFAULT_STATE_PATH,
) -> bool:
    """Prevent duplicate or stale alerts for candles at or before the last alerted timestamp."""
    state = _load_state(state_path)
    last_ts = state.get("last_alert_candle", {}).get(symbol)
    if not last_ts:
        return False
    try:
        return candle_time <= datetime.fromisoformat(last_ts)
    except ValueError:
        return last_ts == candle_time.isoformat()


def mark_candle_alerted(
    symbol: str,
    candle_time: datetime,
    state_path: Path = DEFAULT_STATE_PATH,
) -> None:
    state = _load_state(state_path)
    state.setdefault("last_alert_candle", {})[symbol] = candle_time.isoformat()
    _save_state(state_path, state)


def format_signal_html(sig: TradeSignal) -> str:
    """Format a TradeSignal into a clean HTML Telegram message."""
    emoji = "🟢" if sig.side == "BUY" else "🔴"
    ts_str = sig.candle_time.strftime("%Y-%m-%d %H:%M IST")
    return (
        f"{emoji} <b>THE TRADE ROOM — {sig.side} SIGNAL</b>\n"
        f"<b>Asset:</b> {sig.symbol} ({sig.profile_name})\n"
        f"<b>Pattern:</b> {sig.pattern}\n"
        f"<b>Closed Bar:</b> {ts_str}\n\n"
        f"<b>Entry:</b> <code>{sig.entry_price:.2f}</code>\n"
        f"<b>Hard SL:</b> <code>{sig.stop_loss:.2f}</code>\n"
        f"<b>TP1 (1:2):</b> <code>{sig.tp1:.2f}</code>\n"
        f"<b>TP2 (1:3+):</b> <code>{sig.tp2:.2f}</code>\n"
        f"<b>Position Size:</b> <code>{sig.position_size}</code> ({sig.risk_pct*100:.1f}% risk)\n\n"
        f"<b>Filters:</b> ADX={sig.adx_14:.1f} | Slope9={sig.slope_deg_9:.1f}° | "
        f"Slope15={sig.slope_deg_15:.1f}° | ATR={sig.atr_14:.2f}"
    )


def send_telegram_message(
    html_text: str,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    timeout: int = 15,
) -> dict:
    """Send an HTML message via Telegram Bot API."""
    token = (bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (chat_id or os.getenv("TELEGRAM_CHAT_ID", "")).strip()

    if not token or token == "your_telegram_bot_token_here":
        raise TelegramError("TELEGRAM_BOT_TOKEN is not configured in .env.")
    if not cid or cid == "your_numeric_chat_id_here":
        raise TelegramError("TELEGRAM_CHAT_ID is not configured in .env.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": cid, "text": html_text, "parse_mode": "HTML"},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok"):
        raise TelegramError(f"Telegram API rejected message: {data}")
    return data


def format_crossover_html(alert: CrossoverAlert) -> str:
    """Format a pure 9/15 EMA crossover + ADX trending alert (no BUY/SELL entry info)."""
    if alert.direction == "BULLISH":
        badge = "🟢 Bullish Cross (EMA 9 crossed ABOVE EMA 15)"
    else:
        badge = "🔴 Bearish Cross (EMA 9 crossed BELOW EMA 15)"
    ts_str = alert.candle_time.strftime("%Y-%m-%d %H:%M IST")
    return (
        f"🔔 <b>{alert.symbol} — 9/15 EMA CROSSOVER + ADX ALERT</b>\n"
        f"<b>Cross:</b> {badge}\n"
        f"<b>Timeframe:</b> {alert.timeframe} (Closed Candle)\n"
        f"<b>Closed Bar:</b> {ts_str}\n\n"
        f"<b>Close Price:</b> <code>{alert.close_price:.2f}</code>\n"
        f"<b>EMA 9:</b> <code>{alert.ema_9:.2f}</code>\n"
        f"<b>EMA 15:</b> <code>{alert.ema_15:.2f}</code>\n"
        f"<b>ADX(14):</b> <code>{alert.adx_14:.1f}</code> (Trending ≥ {alert.adx_min:.1f})\n"
        f"<b>+DI / -DI:</b> <code>{alert.plus_di:.1f} / {alert.minus_di:.1f}</code>"
    )


def send_crossover_alert(
    alert: CrossoverAlert,
    state_path: Path = DEFAULT_STATE_PATH,
    dry_run: bool = False,
) -> bool:
    """Send 9/15 EMA crossover + ADX alert only once per closed candle timestamp."""
    lock_key = f"{alert.symbol}:CROSSOVER"
    if is_duplicate_candle(lock_key, alert.candle_time, state_path=state_path):
        return False

    msg = format_crossover_html(alert)
    if not dry_run:
        send_telegram_message(msg)
    mark_candle_alerted(lock_key, alert.candle_time, state_path=state_path)
    return True


def send_signal_alert(
    sig: TradeSignal,
    state_path: Path = DEFAULT_STATE_PATH,
    dry_run: bool = False,
) -> bool:
    """Send signal alert only once per closed candle timestamp."""
    if is_duplicate_candle(sig.symbol, sig.candle_time, state_path=state_path):
        return False

    msg = format_signal_html(sig)
    if not dry_run:
        send_telegram_message(msg)
    mark_candle_alerted(sig.symbol, sig.candle_time, state_path=state_path)
    return True
