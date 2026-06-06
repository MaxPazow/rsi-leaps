from __future__ import annotations

import numpy as np
import pandas as pd

from .options import bs_call_price, iv_scenarios, solve_strike_for_delta

TIME_EXIT_WEEKS = {
    "time_6m": 26,
    "time_9m": 39,
    "time_12m": 52,
}

DEFAULT_CONTRACTS = (("ATM", "atm"), ("DELTA70", "delta70"), ("ITM15", "itm15"))
DEFAULT_EXIT_MODELS = ("time_9m", "rsi_gt_50", "reclaim_20w")


def _resolve_exit_index(
    weekly_close: pd.Series,
    weekly_rsi: pd.Series,
    ma20: pd.Series,
    ma50: pd.Series,
    entry_idx: int,
    expiry_idx: int,
    data_end_reason: str,
    exit_model: str,
) -> tuple[int, str]:
    if exit_model in TIME_EXIT_WEEKS:
        idx = entry_idx + TIME_EXIT_WEEKS[exit_model]
        if idx >= len(weekly_close):
            return len(weekly_close) - 1, "data_end"
        if idx > expiry_idx:
            return expiry_idx, data_end_reason
        return idx, exit_model

    search_slice = slice(entry_idx + 1, expiry_idx + 1)

    if exit_model == "rsi_gt_40":
        future = weekly_rsi.iloc[search_slice]
        hits = future[future > 40].index
        if len(hits) > 0:
            return weekly_close.index.get_loc(hits[0]), exit_model
        return expiry_idx, data_end_reason

    if exit_model == "rsi_gt_50":
        future = weekly_rsi.iloc[search_slice]
        hits = future[future > 50].index
        if len(hits) > 0:
            return weekly_close.index.get_loc(hits[0]), exit_model
        return expiry_idx, data_end_reason

    if exit_model == "reclaim_20w":
        future = weekly_close.iloc[search_slice] > ma20.iloc[search_slice]
        hits = future[future].index
        if len(hits) > 0:
            return weekly_close.index.get_loc(hits[0]), exit_model
        return expiry_idx, data_end_reason

    if exit_model == "reclaim_50w":
        future = weekly_close.iloc[search_slice] > ma50.iloc[search_slice]
        hits = future[future].index
        if len(hits) > 0:
            return weekly_close.index.get_loc(hits[0]), exit_model
        return expiry_idx, data_end_reason

    raise ValueError(f"Unknown exit model: {exit_model}")


def _strike_for_type(
    contract_type: str,
    spot: float,
    target_delta: float,
    T_years: float,
    r: float,
    q: float,
    sigma_entry: float,
) -> float:
    if contract_type == "atm":
        return float(spot)
    if contract_type == "delta70":
        return float(solve_strike_for_delta(spot, target_delta, T_years, r, q, sigma_entry))
    if contract_type == "itm15":
        return float(0.85 * spot)
    raise ValueError(f"Unknown contract type: {contract_type}")


def simulate_leaps(
    weekly_close: pd.Series,
    weekly_rsi: pd.Series,
    signal_mask: pd.Series,
    r: float = 0.03,
    q: float = 0.015,
    sigma_entry: float = 0.25,
    T_years: float = 1.5,
    contracts: tuple[tuple[str, str], ...] = DEFAULT_CONTRACTS,
    exit_models: tuple[str, ...] = DEFAULT_EXIT_MODELS,
    entry_lag_weeks: int = 1,
    delta_target: float = 0.70,
) -> pd.DataFrame:
    """Simulate LEAPS returns with no-lookahead entries and expiry-safe exits."""
    ma20 = weekly_close.rolling(20).mean()
    ma50 = weekly_close.rolling(50).mean()

    signal_dates = weekly_close.index[signal_mask.fillna(False)]
    rows: list[dict[str, object]] = []

    total_weeks = int(round(T_years * 52))
    if total_weeks <= 0:
        raise ValueError("T_years must map to at least 1 week")

    for signal_dt in signal_dates:
        signal_idx = weekly_close.index.get_loc(signal_dt)
        entry_idx = signal_idx + entry_lag_weeks
        if entry_idx >= len(weekly_close):
            continue

        entry_dt = weekly_close.index[entry_idx]
        spot_entry = float(weekly_close.iloc[entry_idx])

        expiry_target_idx = entry_idx + total_weeks
        if expiry_target_idx < len(weekly_close):
            expiry_idx = expiry_target_idx
            expiry_reason = "expiry"
        else:
            expiry_idx = len(weekly_close) - 1
            expiry_reason = "data_end"

        expiry_dt = weekly_close.index[expiry_idx]

        strikes = {
            contract_name: _strike_for_type(
                contract_type,
                spot_entry,
                delta_target,
                T_years,
                r,
                q,
                sigma_entry,
            )
            for contract_name, contract_type in contracts
        }

        exit_vols = iv_scenarios(sigma_entry)

        for exit_model in exit_models:
            exit_idx, exit_reason = _resolve_exit_index(
                weekly_close=weekly_close,
                weekly_rsi=weekly_rsi,
                ma20=ma20,
                ma50=ma50,
                entry_idx=entry_idx,
                expiry_idx=expiry_idx,
                data_end_reason=expiry_reason,
                exit_model=exit_model,
            )

            exit_dt = weekly_close.index[exit_idx]
            spot_exit = float(weekly_close.iloc[exit_idx])

            weeks_held = max(0, exit_idx - entry_idx)
            T_remaining = max(0.0, T_years - (weeks_held / 52.0))

            for contract_name, strike in strikes.items():
                entry_price = bs_call_price(spot_entry, strike, T_years, r, q, sigma_entry)

                for iv_case, sigma_exit in exit_vols.items():
                    exit_price = bs_call_price(spot_exit, strike, T_remaining, r, q, sigma_exit)
                    ret = np.nan if entry_price <= 0 else ((exit_price / entry_price) - 1.0)

                    rows.append(
                        {
                            "signal_date": signal_dt,
                            "entry_date": entry_dt,
                            "expiry_date": expiry_dt,
                            "exit_date": exit_dt,
                            "exit_model": exit_model,
                            "exit_reason": exit_reason,
                            "contract": contract_name,
                            "iv_case": iv_case,
                            "S0": spot_entry,
                            "S1": spot_exit,
                            "K": strike,
                            "T_years": T_years,
                            "weeks_held": weeks_held,
                            "sigma_entry": sigma_entry,
                            "sigma_exit": sigma_exit,
                            "entry_price": entry_price,
                            "exit_price": exit_price,
                            "ret_pct": 100.0 * ret,
                        }
                    )

    return pd.DataFrame(rows)


def summarize_returns(
    trades: pd.DataFrame,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["n", "mean", "median", "p10", "p90", "win_rate"])

    cols = group_cols or ["contract", "exit_model", "iv_case"]
    rows: list[dict[str, object]] = []

    for group_keys, group_df in trades.groupby(cols):
        returns = group_df["ret_pct"].dropna().values

        row: dict[str, object] = {}
        if isinstance(group_keys, tuple):
            for i, key in enumerate(cols):
                row[key] = group_keys[i]
        else:
            row[cols[0]] = group_keys

        if len(returns) == 0:
            row.update({"n": 0, "mean": np.nan, "median": np.nan, "p10": np.nan, "p90": np.nan, "win_rate": np.nan})
        else:
            row.update(
                {
                    "n": int(len(returns)),
                    "mean": float(returns.mean()),
                    "median": float(np.median(returns)),
                    "p10": float(np.percentile(returns, 10)),
                    "p90": float(np.percentile(returns, 90)),
                    "win_rate": float((returns > 0).mean()),
                }
            )

        rows.append(row)

    return pd.DataFrame(rows)
