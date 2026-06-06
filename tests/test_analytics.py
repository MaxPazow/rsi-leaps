import pandas as pd

from rsi_tracker.analytics import forward_returns_daily


def test_forward_returns_use_next_trading_day_entry():
    index = pd.bdate_range("2024-01-01", periods=6)
    prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0], index=index)

    signal_dates = pd.DatetimeIndex([index[1]])  # signal at 101.0 close
    stats = forward_returns_daily(prices, signal_dates, horizons={"H1": 1})

    # Entry should be index[2] (102.0), exit index[3] (103.0)
    expected = (103.0 / 102.0) - 1.0

    assert stats["H1"] is not None
    assert stats["H1"]["n"] == 1
    assert abs(stats["H1"]["mean"] - expected) < 1e-12
