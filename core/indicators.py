"""Pure pandas/numpy technical indicators with zero C-compiled dependencies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    """Calculate Exponential Moving Average matching TradingView."""
    return series.ewm(span=span, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Wilder's Average True Range (ATR) using RMA smoothing."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_wilder_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Calculate Wilder's +DI, -DI, and ADX(14) using ewm(alpha=1/period)."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    alpha = 1.0 / period
    tr_rma = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_dm_rma = pd.Series(plus_dm, index=df.index).ewm(alpha=alpha, adjust=False).mean()
    minus_dm_rma = pd.Series(minus_dm, index=df.index).ewm(alpha=alpha, adjust=False).mean()

    safe_tr = tr_rma.replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm_rma / safe_tr)
    minus_di = 100.0 * (minus_dm_rma / safe_tr)

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    adx = dx.ewm(alpha=alpha, adjust=False).mean()

    return pd.DataFrame(
        {
            "plus_di": plus_di.fillna(0.0),
            "minus_di": minus_di.fillna(0.0),
            "adx": adx.fillna(0.0),
        },
        index=df.index,
    )


def add_indicators(
    df: pd.DataFrame,
    ema_fast: int = 9,
    ema_slow: int = 15,
    ema_trend: int = 200,
    atr_period: int = 14,
    adx_period: int = 14,
) -> pd.DataFrame:
    """Attach EMA 9/15/200, ATR(14), Wilder ADX(14), and ATR-normalized 30 deg slopes."""
    out = df.copy()
    close = out["close"].astype(float)

    out["ema_9"] = compute_ema(close, ema_fast)
    out["ema_15"] = compute_ema(close, ema_slow)
    out["ema_200"] = compute_ema(close, ema_trend)
    out["atr_14"] = compute_atr(out, atr_period)

    adx_df = compute_wilder_adx(out, adx_period)
    out["plus_di"] = adx_df["plus_di"]
    out["minus_di"] = adx_df["minus_di"]
    out["adx_14"] = adx_df["adx"]

    # Scale-invariant ATR-normalized slope over 3 closed bars (Section 3.2)
    ema9_delta = (out["ema_9"] - out["ema_9"].shift(3)) / 3.0
    ema15_delta = (out["ema_15"] - out["ema_15"].shift(3)) / 3.0
    denom = (out["atr_14"] * 0.5).replace(0.0, np.nan)

    out["slope_deg_9"] = np.degrees(np.arctan(ema9_delta / denom)).fillna(0.0)
    out["slope_deg_15"] = np.degrees(np.arctan(ema15_delta / denom)).fillna(0.0)

    out["body"] = (out["close"] - out["open"]).abs()
    out["avg_body_10"] = out["body"].rolling(10, min_periods=1).mean()
    return out


def check_trend_regime(
    row: pd.Series,
    use_ema_trend: bool = True,
    adx_min: float = 20.0,
    min_slope_fast: float = 30.0,
    min_slope_slow: float = 20.0,
) -> tuple[bool, bool, str]:
    """Check whether BUY or SELL trend alignment and anti-sideways slope/ADX hold."""
    if float(row["adx_14"]) < adx_min:
        return False, False, f"ADX {row['adx_14']:.1f} < {adx_min}"

    close = float(row["close"])
    ema9 = float(row["ema_9"])
    ema15 = float(row["ema_15"])
    ema200 = float(row["ema_200"])
    s9 = float(row["slope_deg_9"])
    s15 = float(row["slope_deg_15"])

    buy_macro = (close > ema200) if use_ema_trend else True
    sell_macro = (close < ema200) if use_ema_trend else True

    buy_ok = buy_macro and ema9 > ema15 and s9 >= min_slope_fast and s15 >= min_slope_slow
    sell_ok = sell_macro and ema9 < ema15 and s9 <= -min_slope_fast and s15 <= -min_slope_slow

    if not buy_ok and not sell_ok:
        return False, False, f"Trend/slope inactive (s9={s9:.1f}, s15={s15:.1f})"
    return buy_ok, sell_ok, "OK"
