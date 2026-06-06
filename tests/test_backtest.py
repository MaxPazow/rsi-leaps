import numpy as np
import pandas as pd

from rsi_tracker.backtest import simulate_leaps


def _base_inputs(periods: int = 90):
    index = pd.date_range("2020-01-03", periods=periods, freq="W-FRI")
    weekly_close = pd.Series(np.linspace(100.0, 140.0, periods), index=index)
    weekly_rsi = pd.Series(10.0, index=index)
    signal_mask = pd.Series(False, index=index)
    signal_mask.iloc[10] = True
    return weekly_close, weekly_rsi, signal_mask


def test_exit_defaults_to_expiry_when_no_signal_hit():
    weekly_close, weekly_rsi, signal_mask = _base_inputs(periods=90)

    trades = simulate_leaps(
        weekly_close=weekly_close,
        weekly_rsi=weekly_rsi,
        signal_mask=signal_mask,
        T_years=0.5,
        contracts=(("ATM", "atm"),),
        exit_models=("rsi_gt_50",),
        sigma_entry=0.25,
        entry_lag_weeks=1,
    )

    # signal idx 10 -> entry idx 11 -> expiry idx 37 (26 weeks later)
    expected_exit_date = weekly_close.index[37]

    assert not trades.empty
    assert set(trades["exit_reason"]) == {"expiry"}
    assert set(trades["exit_date"]) == {expected_exit_date}
    assert set(trades["weeks_held"]) == {26}


def test_time_exit_cannot_go_past_expiry():
    weekly_close, weekly_rsi, signal_mask = _base_inputs(periods=90)

    trades = simulate_leaps(
        weekly_close=weekly_close,
        weekly_rsi=weekly_rsi,
        signal_mask=signal_mask,
        T_years=0.5,
        contracts=(("ATM", "atm"),),
        exit_models=("time_12m",),
        sigma_entry=0.25,
        entry_lag_weeks=1,
    )

    expected_exit_date = weekly_close.index[37]

    assert not trades.empty
    assert set(trades["exit_reason"]) == {"expiry"}
    assert set(trades["exit_date"]) == {expected_exit_date}


def test_data_end_reason_when_not_enough_bars_to_expiry():
    weekly_close, weekly_rsi, signal_mask = _base_inputs(periods=30)

    trades = simulate_leaps(
        weekly_close=weekly_close,
        weekly_rsi=weekly_rsi,
        signal_mask=signal_mask,
        T_years=1.5,
        contracts=(("ATM", "atm"),),
        exit_models=("rsi_gt_50",),
        sigma_entry=0.25,
        entry_lag_weeks=1,
    )

    assert not trades.empty
    assert set(trades["exit_reason"]) == {"data_end"}
    assert set(trades["exit_date"]) == {weekly_close.index[-1]}
