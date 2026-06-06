from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class PriceData:
    close: pd.DataFrame
    adj_close: pd.DataFrame


def _as_frame(series_or_df: pd.Series | pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if isinstance(series_or_df, pd.Series):
        return series_or_df.to_frame(name=tickers[0])
    return series_or_df


def fetch_prices(tickers: list[str], start: str, end: str | None = None) -> PriceData:
    """Fetch daily prices from Yahoo Finance.

    Uses non-dividend-adjusted close for options simulation consistency.
    """
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
    )

    if raw.empty:
        raise ValueError("No price data returned from yfinance")

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
        adj_close = raw["Adj Close"] if "Adj Close" in raw.columns.get_level_values(0) else close.copy()
    else:
        close = raw["Close"]
        adj_close = raw["Adj Close"] if "Adj Close" in raw else close

    close = _as_frame(close, tickers).dropna(how="all")
    adj_close = _as_frame(adj_close, tickers).dropna(how="all")

    # Keep only requested tickers that are present.
    available = [ticker for ticker in tickers if ticker in close.columns]
    if not available:
        raise ValueError("None of the requested tickers are available in returned data")

    return PriceData(close=close[available], adj_close=adj_close[available])


def to_weekly_close(close_df: pd.DataFrame) -> pd.DataFrame:
    """Weekly close aligned to Friday (last trading day of week)."""
    return close_df.resample("W-FRI").last().dropna(how="all")


def next_trading_day(index: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp | None:
    pos = index.searchsorted(dt, side="right")
    if pos >= len(index):
        return None
    return index[pos]
