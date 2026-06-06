from __future__ import annotations

import pandas as pd


def rsi_wilder(series: pd.Series, period: int) -> pd.Series:
    """Compute RSI using Wilder's smoothing method."""
    if period <= 0:
        raise ValueError("period must be > 0")

    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()

    rsi = pd.Series(index=series.index, dtype=float)

    avg_gain_run = None
    avg_loss_run = None
    for idx in range(len(series)):
        if idx < period:
            continue

        if idx == period:
            avg_gain_run = avg_gain.iloc[idx]
            avg_loss_run = avg_loss.iloc[idx]
        else:
            avg_gain_run = ((avg_gain_run * (period - 1)) + gain.iloc[idx]) / period
            avg_loss_run = ((avg_loss_run * (period - 1)) + loss.iloc[idx]) / period

        if avg_loss_run == 0:
            rsi.iloc[idx] = 100.0
        else:
            rs = avg_gain_run / avg_loss_run
            rsi.iloc[idx] = 100.0 - (100.0 / (1.0 + rs))

    return rsi
