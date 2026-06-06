from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAY_MAP = {
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "12M": 252,
    "24M": 504,
}


def frequency_stats(event_mask: pd.Series) -> dict[str, object]:
    years = event_mask.index.year
    counts = event_mask.groupby(years).sum().astype(int)

    if len(counts) == 0:
        return {"mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0, "counts_by_year": counts}

    return {
        "mean": float(counts.mean()),
        "median": float(counts.median()),
        "p10": float(np.percentile(counts, 10)),
        "p90": float(np.percentile(counts, 90)),
        "counts_by_year": counts,
    }


def cluster_lengths(cluster_mask: pd.Series) -> dict[str, float | int]:
    lengths: list[int] = []
    run = 0

    for value in cluster_mask.fillna(False).values:
        if value:
            run += 1
        elif run > 0:
            lengths.append(run)
            run = 0

    if run > 0:
        lengths.append(run)

    if not lengths:
        return {"mean_len": 0.0, "max_len": 0}

    return {"mean_len": float(np.mean(lengths)), "max_len": int(np.max(lengths))}


def forward_returns_daily(
    daily_close: pd.Series,
    signal_dates: pd.DatetimeIndex,
    horizons: dict[str, int] | None = None,
) -> dict[str, dict[str, float | int] | None]:
    """Forward returns using entry on next trading day after signal."""
    out: dict[str, dict[str, float | int] | None] = {}
    close = daily_close.dropna()
    idx = close.index

    horizon_map = horizons or TRADING_DAY_MAP

    for label, trading_days in horizon_map.items():
        returns: list[float] = []
        for signal_dt in signal_dates:
            entry_pos = idx.searchsorted(signal_dt, side="right")
            if entry_pos >= len(close):
                continue

            exit_pos = entry_pos + trading_days
            if exit_pos >= len(close):
                continue

            entry_price = close.iloc[entry_pos]
            exit_price = close.iloc[exit_pos]
            returns.append((exit_price / entry_price) - 1.0)

        if not returns:
            out[label] = None
            continue

        arr = np.array(returns)
        out[label] = {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
            "n": int(len(arr)),
        }

    return out
