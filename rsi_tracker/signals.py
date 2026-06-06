from __future__ import annotations

import pandas as pd

from .indicators import rsi_wilder


def build_signals(weekly_close: pd.Series, rsi_period: int, level: float = 30.0):
    """Build RSI event masks.

    Returns:
        tuple[rsi, in_zone_mask, first_touch_mask]
    """
    rsi = rsi_wilder(weekly_close, rsi_period)
    in_zone = rsi < level
    first_touch = in_zone & ~in_zone.shift(1, fill_value=False)
    return rsi, in_zone, first_touch
