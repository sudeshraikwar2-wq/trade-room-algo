"""Twelve Data REST feed adapter (260 candles, UTC -> IST) + synthetic backtest loader."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
TWELVEDATA_URL = "https://api.twelvedata.com/time_series"


class DataFeedError(RuntimeError):
    """Raised when market data cannot be retrieved or validated."""


def fetch_twelvedata_ohlcv(
    symbol: str,
    interval: str = "5min",
    outputsize: int = 260,
    api_key: Optional[str] = None,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Twelve Data REST API and normalize timestamps to IST."""
    key = api_key or os.getenv("TWELVEDATA_API_KEY", "").strip()
    if not key or key == "your_twelvedata_key_here":
        raise DataFeedError(
            "TWELVEDATA_API_KEY is not configured in .env. Please add your Twelve Data key."
        )

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "timezone": "UTC",
        "apikey": key,
    }
    try:
        resp = requests.get(TWELVEDATA_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        safe_msg = str(exc).replace(key, "***")
        raise DataFeedError(f"Twelve Data request failed for {symbol}: {safe_msg}") from None

    if payload.get("status") == "error" or "values" not in payload:
        raise DataFeedError(f"Twelve Data API error for {symbol}: {payload.get('message', payload)}")

    df = pd.DataFrame(payload["values"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(IST)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(float) if "volume" in df.columns else 0.0

    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def load_csv_ohlcv(csv_path: str) -> pd.DataFrame:
    """Load historical OHLCV CSV and normalize datetime to IST."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "datetime" not in df.columns:
        raise DataFeedError("CSV must contain a 'datetime' column.")
    dt = pd.to_datetime(df["datetime"])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("UTC").dt.tz_convert(IST)
    else:
        dt = dt.dt.tz_convert(IST)
    df["datetime"] = dt
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df.sort_values("datetime").reset_index(drop=True)


def generate_sample_xauusd_data(num_bars: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic multi-session 5m XAUUSD trend/pullback OHLCV data for offline testing."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 5, 12, 30, tzinfo=IST)

    rows = []
    price = 2650.0
    ema9_est = price
    ema15_est = price
    regime_len = 0
    regime_dir = 1

    for i in range(num_bars):
        ts = start + timedelta(minutes=5 * i)
        if regime_len <= 0:
            regime_dir = int(rng.choice([-1, 1, 0], p=[0.40, 0.40, 0.20]))
            regime_len = int(rng.integers(40, 95))
        regime_len -= 1

        drift = regime_dir * 0.65
        noise = float(rng.normal(0, 0.55))
        open_p = price
        close_p = open_p + drift + noise
        wick_up = abs(float(rng.normal(0.35, 0.2)))
        wick_dn = abs(float(rng.normal(0.35, 0.2)))

        # Periodically shape clean EMA-zone pullback Pin Bars during active trends
        if regime_dir == 1 and (i % 12 == 8):
            open_p = ema9_est + 0.35
            close_p = ema9_est + 0.95
            wick_dn = max(1.6, abs(open_p - ema15_est) + 0.85)
            wick_up = 0.08
        elif regime_dir == -1 and (i % 12 == 8):
            open_p = ema9_est - 0.35
            close_p = ema9_est - 0.95
            wick_up = max(1.6, abs(ema15_est - open_p) + 0.85)
            wick_dn = 0.08

        high_p = max(open_p, close_p) + wick_up
        low_p = min(open_p, close_p) - wick_dn

        rows.append(
            {
                "datetime": ts,
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": float(rng.integers(120, 950)),
            }
        )
        price = close_p
        ema9_est = (2 / 10) * price + (8 / 10) * ema9_est
        ema15_est = (2 / 16) * price + (14 / 16) * ema15_est

    return pd.DataFrame(rows)
