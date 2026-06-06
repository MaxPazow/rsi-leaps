from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from .analytics import cluster_lengths, forward_returns_daily, frequency_stats
from .backtest import simulate_leaps, summarize_returns
from .data import fetch_prices, next_trading_day, to_weekly_close
from .reporting import current_rsi_snapshot, write_markdown_report
from .signals import build_signals

DEFAULT_TICKERS = ["SPY", "QQQ"]
DEFAULT_RSI_PERIODS = [14, 10, 21]
DEFAULT_Q = {"SPY": 0.015, "QQQ": 0.006}
DEFAULT_SIGMA_ENTRY = {"SPY": 0.28, "QQQ": 0.32}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RSI weekly tracker + LEAPS backtest harness")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--start", default="2008-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--rsi-periods", nargs="+", type=int, default=DEFAULT_RSI_PERIODS)
    parser.add_argument("--rsi-level", type=float, default=30.0)
    parser.add_argument("--output-dir", default="outputs", help="Root directory for run outputs.")
    parser.add_argument("--run-id", default=None, help="Optional custom run id for dated output folders.")
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write files directly into --output-dir instead of dated run folders.",
    )
    parser.add_argument("--risk-free", type=float, default=0.03)
    parser.add_argument("--default-dividend-yield", type=float, default=0.01)
    parser.add_argument("--default-sigma-entry", type=float, default=0.25)
    parser.add_argument("--tenor-years", type=float, default=1.5)
    parser.add_argument("--skip-leaps", action="store_true")
    parser.add_argument("--snapshot-rsi-period", type=int, default=14)
    return parser.parse_args(argv)


def _flatten_frequency_stats(
    ticker: str,
    rsi_period: int,
    metric: str,
    freq: dict[str, object],
    clusters: dict[str, float | int] | None = None,
) -> dict[str, object]:
    row = {
        "ticker": ticker,
        "rsi_period": rsi_period,
        "metric": metric,
        "mean": freq["mean"],
        "median": freq["median"],
        "p10": freq["p10"],
        "p90": freq["p90"],
        "counts_by_year": freq["counts_by_year"].to_json(),
    }
    if clusters:
        row.update(clusters)
    return row


def _sanitize_run_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip())
    cleaned = cleaned.strip("-_")
    if not cleaned:
        raise ValueError("run-id must include at least one alphanumeric character")
    return cleaned


def build_run_directory(
    output_root: Path,
    run_id: str | None = None,
    flat_output: bool = False,
    now: datetime | None = None,
) -> Path:
    if flat_output:
        return output_root

    ts = now or datetime.now()
    date_part = ts.strftime("%Y-%m-%d")
    run_part = _sanitize_run_id(run_id) if run_id else ts.strftime("%H%M%S")
    return output_root / date_part / run_part


def _write_run_manifest(run_dir: Path, args: argparse.Namespace) -> Path:
    payload = {
        "created_at_local": datetime.now().astimezone().isoformat(),
        "output_path": str(run_dir.resolve()),
        "args": vars(args),
    }
    path = run_dir / "run_manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def run(args: argparse.Namespace) -> int:
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = build_run_directory(
        output_root=output_root,
        run_id=args.run_id,
        flat_output=args.flat_output,
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    price_data = fetch_prices(args.tickers, args.start, args.end)
    daily_close = price_data.close
    weekly_close = to_weekly_close(daily_close)

    snapshot = current_rsi_snapshot(
        daily_close=daily_close,
        weekly_close=weekly_close,
        tickers=args.tickers,
        rsi_period=args.snapshot_rsi_period,
        level=args.rsi_level,
    )
    snapshot_path = run_dir / "current_rsi_snapshot.csv"
    snapshot.to_csv(snapshot_path, index=False)

    events_rows: list[dict[str, object]] = []
    freq_rows: list[dict[str, object]] = []
    forward_rows: list[dict[str, object]] = []
    leaps_trades_frames: list[pd.DataFrame] = []
    leaps_summary_frames: list[pd.DataFrame] = []

    for ticker in args.tickers:
        if ticker not in weekly_close.columns:
            continue

        w = weekly_close[ticker].dropna()
        d = daily_close[ticker].dropna()

        if w.empty or d.empty:
            continue

        for rsi_period in args.rsi_periods:
            rsi, cluster_mask, first_touch = build_signals(w, rsi_period, args.rsi_level)

            freq_first = frequency_stats(first_touch)
            freq_cluster = frequency_stats(cluster_mask)
            clusters = cluster_lengths(cluster_mask)

            freq_rows.append(_flatten_frequency_stats(ticker, rsi_period, "first_touch_events_per_year", freq_first))
            freq_rows.append(
                _flatten_frequency_stats(
                    ticker,
                    rsi_period,
                    "cluster_weeks_per_year",
                    freq_cluster,
                    clusters=clusters,
                )
            )

            event_dates = w.index[first_touch.fillna(False)]
            for signal_dt in event_dates:
                entry_dt = next_trading_day(d.index, signal_dt)
                events_rows.append(
                    {
                        "ticker": ticker,
                        "rsi_period": rsi_period,
                        "signal_date": signal_dt.date().isoformat(),
                        "entry_date": entry_dt.date().isoformat() if entry_dt is not None else None,
                    }
                )

            fwd = forward_returns_daily(d, event_dates)
            for horizon, stats in fwd.items():
                if stats is None:
                    forward_rows.append(
                        {
                            "ticker": ticker,
                            "rsi_period": rsi_period,
                            "horizon": horizon,
                            "n": 0,
                            "mean": None,
                            "median": None,
                            "p10": None,
                            "p90": None,
                        }
                    )
                    continue

                forward_rows.append(
                    {
                        "ticker": ticker,
                        "rsi_period": rsi_period,
                        "horizon": horizon,
                        **stats,
                    }
                )

            if args.skip_leaps:
                continue

            q = DEFAULT_Q.get(ticker, args.default_dividend_yield)
            sigma_entry = DEFAULT_SIGMA_ENTRY.get(ticker, args.default_sigma_entry)

            trades = simulate_leaps(
                weekly_close=w,
                weekly_rsi=rsi,
                signal_mask=first_touch,
                r=args.risk_free,
                q=q,
                sigma_entry=sigma_entry,
                T_years=args.tenor_years,
                entry_lag_weeks=1,
            )

            if trades.empty:
                continue

            trades.insert(0, "ticker", ticker)
            trades.insert(1, "rsi_period", rsi_period)
            leaps_trades_frames.append(trades)

            summary = summarize_returns(
                trades,
                group_cols=["ticker", "rsi_period", "contract", "exit_model", "iv_case", "exit_reason"],
            )
            leaps_summary_frames.append(summary)

    events_df = pd.DataFrame(events_rows)
    freq_df = pd.DataFrame(freq_rows)
    forward_df = pd.DataFrame(forward_rows)
    leaps_trades_df = pd.concat(leaps_trades_frames, ignore_index=True) if leaps_trades_frames else pd.DataFrame()
    leaps_summary_df = pd.concat(leaps_summary_frames, ignore_index=True) if leaps_summary_frames else pd.DataFrame()

    events_path = run_dir / "events_first_touch.csv"
    freq_path = run_dir / "frequency_summary.csv"
    forward_path = run_dir / "forward_returns_summary.csv"
    leaps_trades_path = run_dir / "leaps_trades.csv"
    leaps_summary_path = run_dir / "leaps_summary.csv"
    report_path = run_dir / "report.md"

    events_df.to_csv(events_path, index=False)
    freq_df.to_csv(freq_path, index=False)
    forward_df.to_csv(forward_path, index=False)
    leaps_trades_df.to_csv(leaps_trades_path, index=False)
    leaps_summary_df.to_csv(leaps_summary_path, index=False)

    write_markdown_report(
        report_path,
        sections=[
            ("Current RSI Snapshot", snapshot),
            ("Forward Returns (head)", forward_df.head(20)),
            ("LEAPS Summary (head)", leaps_summary_df.head(30)),
        ],
    )

    manifest_path = _write_run_manifest(run_dir, args)
    latest_path = output_root / "latest_run.txt"
    latest_path.write_text(str(run_dir.resolve()), encoding="utf-8")

    print("RSI tracker run complete")
    print(f"- Run directory: {run_dir}")
    print(f"- Snapshot: {snapshot_path}")
    print(f"- Events:   {events_path}")
    print(f"- Frequency:{freq_path}")
    print(f"- Forward:  {forward_path}")
    print(f"- LEAPS trades:  {leaps_trades_path}")
    print(f"- LEAPS summary: {leaps_summary_path}")
    print(f"- Markdown report: {report_path}")
    print(f"- Manifest: {manifest_path}")
    print(f"- Latest pointer: {latest_path}")

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run(args)
