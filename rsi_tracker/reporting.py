from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import next_trading_day
from .signals import build_signals


def current_rsi_snapshot(
    daily_close: pd.DataFrame,
    weekly_close: pd.DataFrame,
    tickers: list[str],
    rsi_period: int,
    level: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for ticker in tickers:
        if ticker not in weekly_close.columns:
            continue

        weekly_series = weekly_close[ticker].dropna()
        if weekly_series.empty:
            continue

        rsi, in_zone, first_touch = build_signals(weekly_series, rsi_period, level)

        last_dt = weekly_series.index[-1]
        next_trade_dt = next_trading_day(daily_close[ticker].dropna().index, last_dt)

        rows.append(
            {
                "ticker": ticker,
                "week_close_date": last_dt.date().isoformat(),
                "week_close": float(weekly_series.iloc[-1]),
                "rsi_period": rsi_period,
                "rsi_value": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else None,
                "below_level": bool(in_zone.iloc[-1]),
                "first_touch": bool(first_touch.iloc[-1]),
                "next_trading_day": next_trade_dt.date().isoformat() if next_trade_dt is not None else None,
            }
        )

    return pd.DataFrame(rows)


def write_markdown_report(path: Path, sections: list[tuple[str, pd.DataFrame]]) -> None:
    lines: list[str] = ["# RSI Weekly Tracker Report", ""]

    for title, df in sections:
        lines.append(f"## {title}")
        lines.append("")
        if df.empty:
            lines.append("No rows.")
            lines.append("")
            continue
        lines.append(df.to_markdown(index=False))
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
