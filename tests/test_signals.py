import pandas as pd

from rsi_tracker.signals import build_signals


def test_first_touch_only_once_in_sustained_oversold_cluster():
    index = pd.date_range("2024-01-05", periods=8, freq="W-FRI")
    series = pd.Series([10.0, 9.0, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5], index=index)

    _, cluster, first_touch = build_signals(series, rsi_period=2, level=50.0)

    assert cluster.sum() >= 1
    assert first_touch.sum() == 1
    assert first_touch[first_touch].index[0] == cluster[cluster].index[0]
