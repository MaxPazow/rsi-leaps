from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

SUPPORTED_TICKERS = ["TSLA", "AMZN", "SPY", "QQQ", "MSFT", "GOOGL", "AAPL", "NFLX", "META"]
TABLE_FILES = [
    "current_rsi_snapshot.csv",
    "events_first_touch.csv",
    "frequency_summary.csv",
    "forward_returns_summary.csv",
    "leaps_summary.csv",
    "leaps_trades.csv",
]

COLUMN_GUIDE = {
    "current_rsi_snapshot.csv": {
        "ticker": "Symbol being tracked (example: SPY, QQQ).",
        "week_close_date": "Date of the latest weekly close used by the signal.",
        "week_close": "Latest weekly close price.",
        "rsi_period": "RSI lookback period used for this snapshot row.",
        "rsi_value": "Current weekly RSI value.",
        "below_level": "True if current RSI is below the configured level (default 30).",
        "first_touch": "True only on the first week that RSI drops below the level.",
        "next_trading_day": "Next tradable day after the signal week close.",
    },
    "events_first_touch.csv": {
        "ticker": "Symbol that generated the first-touch event.",
        "rsi_period": "RSI period used for this event set.",
        "signal_date": "Weekly close date where first-touch happened.",
        "entry_date": "Next trading day used as no-lookahead entry date.",
    },
    "frequency_summary.csv": {
        "ticker": "Symbol analyzed.",
        "rsi_period": "RSI period used.",
        "metric": "Event type: first-touch count or cluster-weeks count per year.",
        "mean": "Average annual count.",
        "median": "Middle annual count.",
        "p10": "10th percentile of annual count.",
        "p90": "90th percentile of annual count.",
        "counts_by_year": "Raw yearly counts encoded as JSON.",
        "mean_len": "Average cluster length (weeks), when metric is cluster-related.",
        "max_len": "Max cluster length (weeks), when metric is cluster-related.",
    },
    "forward_returns_summary.csv": {
        "ticker": "Symbol analyzed.",
        "rsi_period": "RSI period used.",
        "horizon": "Forward window (1M, 3M, 6M, 12M, 24M trading-day approximations).",
        "n": "Number of events with enough forward data for that horizon.",
        "mean": "Average forward return.",
        "median": "Median forward return.",
        "p10": "10th percentile forward return.",
        "p90": "90th percentile forward return.",
    },
    "leaps_trades.csv": {
        "ticker": "Symbol analyzed.",
        "rsi_period": "RSI period used.",
        "signal_date": "Date the RSI first-touch signal was observed.",
        "entry_date": "Actual simulated entry date (lagged to avoid lookahead).",
        "expiry_date": "Modeled option expiry date.",
        "exit_date": "Exit date from chosen exit rule or forced expiry/data-end.",
        "exit_model": "Exit rule tested (time, RSI threshold, MA reclaim).",
        "exit_reason": "Why trade closed: rule hit, expiry, or data_end.",
        "contract": "Contract flavor (ATM, DELTA70, ITM15).",
        "iv_case": "IV scenario at exit (flat, mean_revert, crush, expand).",
        "S0": "Underlying spot at entry.",
        "S1": "Underlying spot at exit.",
        "K": "Option strike.",
        "T_years": "Initial option tenor in years.",
        "weeks_held": "Holding period in weeks.",
        "sigma_entry": "Entry implied volatility assumption.",
        "sigma_exit": "Exit implied volatility assumption.",
        "entry_price": "Model entry option premium.",
        "exit_price": "Model exit option premium.",
        "ret_pct": "Per-trade percent return.",
    },
    "leaps_summary.csv": {
        "ticker": "Symbol analyzed.",
        "rsi_period": "RSI period used.",
        "contract": "Contract flavor grouped in summary.",
        "exit_model": "Exit rule grouped in summary.",
        "iv_case": "IV scenario grouped in summary.",
        "exit_reason": "Termination reason grouped in summary.",
        "n": "Number of simulated trades in the group.",
        "mean": "Average percent return for the group.",
        "median": "Median percent return for the group.",
        "p10": "10th percentile percent return.",
        "p90": "90th percentile percent return.",
        "win_rate": "Share of trades with positive return.",
    },
}


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_markdown(path: str) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return ""
    return file_path.read_text(encoding="utf-8")


def discover_runs(output_root: Path) -> list[Path]:
    if not output_root.exists():
        return []

    ordered: list[Path] = []

    manifests = sorted(
        output_root.glob("*/*/run_manifest.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for manifest in manifests:
        ordered.append(manifest.parent)

    legacy_candidates = sorted(
        output_root.glob("**/report.md"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for report in legacy_candidates:
        run_dir = report.parent
        if run_dir not in ordered:
            ordered.append(run_dir)

    seen: set[Path] = set()
    deduped: list[Path] = []
    for run_dir in ordered:
        resolved = run_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(run_dir)

    return deduped


def format_run_label(run_dir: Path, output_root: Path) -> str:
    try:
        rel = run_dir.resolve().relative_to(output_root.resolve())
        return str(rel)
    except ValueError:
        return str(run_dir)


def read_manifest(run_dir: Path) -> dict[str, object]:
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        return {}

    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def filter_for_ticker(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df.empty or "ticker" not in df.columns:
        return df

    upper = ticker.upper()
    out = df[df["ticker"].astype(str).str.upper() == upper].copy()
    return out.reset_index(drop=True)


def discover_tickers_in_run(run_dir: Path) -> list[str]:
    found: set[str] = set()
    for filename in TABLE_FILES:
        file_path = run_dir / filename
        if not file_path.exists():
            continue
        df = load_csv(str(file_path))
        if "ticker" not in df.columns:
            continue
        for value in df["ticker"].dropna().astype(str):
            found.add(value.upper())

    return sorted(found)


def run_scan_from_dashboard(
    output_root: Path,
    ticker: str,
    start_date: date,
    skip_leaps: bool,
) -> subprocess.CompletedProcess[str]:
    output_root.mkdir(parents=True, exist_ok=True)
    workspace_dir = Path(__file__).resolve().parent

    cmd = [
        sys.executable,
        "rsi-leaps.py",
        "--tickers",
        ticker,
        "--start",
        start_date.isoformat(),
        "--output-dir",
        str(output_root),
    ]
    if skip_leaps:
        cmd.append("--skip-leaps")

    return subprocess.run(
        cmd,
        cwd=workspace_dir,
        capture_output=True,
        text=True,
    )


def render_data_table(run_dir: Path, filename: str, selected_ticker: str) -> None:
    file_path = run_dir / filename
    st.subheader(filename)
    if not file_path.exists():
        st.info("File not found in this run.")
        return

    raw_df = load_csv(str(file_path))
    df = filter_for_ticker(raw_df, selected_ticker)

    if "ticker" in raw_df.columns:
        st.caption(
            f"Ticker filter: {selected_ticker} | Showing {len(df):,} of {len(raw_df):,} rows | Path: `{file_path}`"
        )
    else:
        st.caption(f"Rows: {len(df):,} | Path: `{file_path}`")

    if df.empty:
        st.info("No rows for this ticker in the selected run.")
    else:
        if filename == "leaps_trades.csv":
            max_rows = st.slider(
                "Rows to preview",
                min_value=50,
                max_value=5000,
                value=300,
                step=50,
                key=f"rows-{filename}-{selected_ticker}",
            )
            st.dataframe(df.head(max_rows), use_container_width=True)
        else:
            st.dataframe(df, use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download filtered {filename}",
        data=csv_bytes,
        file_name=f"{selected_ticker.lower()}_{filename}",
        mime="text/csv",
        key=f"download-{filename}-{selected_ticker}",
    )


def render_report(run_dir: Path) -> None:
    report_path = run_dir / "report.md"
    st.subheader("report.md")
    if not report_path.exists():
        st.info("report.md not found in this run.")
        return

    report_text = load_markdown(str(report_path))
    if not report_text.strip():
        st.info("report.md is present but empty.")
        return

    st.markdown(report_text)


def prefer_ticker(choices: list[str], fallback: str | None = None) -> str:
    if not choices:
        return "SPY"

    if fallback:
        upper = fallback.upper()
        if upper in choices:
            return upper

    remembered = st.session_state.get("selected_ticker")
    if isinstance(remembered, str) and remembered.upper() in choices:
        return remembered.upper()

    return choices[0]


st.set_page_config(page_title="RSI Weekly Dashboard", layout="wide")
st.title("RSI Weekly Tracker Dashboard")

st.sidebar.header("Run New Scan")
output_root_value = st.sidebar.text_input("Outputs root", value="outputs")
output_root = Path(output_root_value).expanduser()

scan_ticker = st.sidebar.selectbox("Ticker to scan", SUPPORTED_TICKERS, index=2)
scan_start = st.sidebar.date_input("Start date", value=date(2008, 1, 1))
scan_skip_leaps = st.sidebar.checkbox("Skip LEAPS simulation (faster)", value=False)

if st.sidebar.button("Run scan", type="primary"):
    with st.spinner(f"Running scan for {scan_ticker}..."):
        result = run_scan_from_dashboard(
            output_root=output_root,
            ticker=scan_ticker,
            start_date=scan_start,
            skip_leaps=scan_skip_leaps,
        )

    st.session_state["last_scan_stdout"] = result.stdout
    st.session_state["last_scan_stderr"] = result.stderr
    st.session_state["selected_ticker"] = scan_ticker

    if result.returncode == 0:
        st.sidebar.success(f"Scan complete for {scan_ticker}.")
        st.rerun()
    else:
        st.sidebar.error(f"Scan failed for {scan_ticker}.")

if st.session_state.get("last_scan_stdout"):
    with st.sidebar.expander("Last scan output", expanded=False):
        st.code(st.session_state["last_scan_stdout"])
if st.session_state.get("last_scan_stderr"):
    with st.sidebar.expander("Last scan errors", expanded=False):
        st.code(st.session_state["last_scan_stderr"])

runs = discover_runs(output_root)

st.sidebar.header("Run Selection")
selected_run: Path | None = None
manifest: dict[str, object] = {}

if runs:
    labels = [format_run_label(run_dir, output_root) for run_dir in runs]
    selected_label = st.sidebar.selectbox("Run", labels, index=0)
    selected_run = runs[labels.index(selected_label)]
    manifest = read_manifest(selected_run)
    st.sidebar.caption(f"Selected: `{selected_run}`")
    if manifest.get("created_at_local"):
        st.sidebar.caption(f"Created: {manifest['created_at_local']}")
else:
    st.sidebar.info("No runs found yet. Use 'Run scan' above.")

if selected_run is not None:
    ticker_choices = discover_tickers_in_run(selected_run)
else:
    ticker_choices = SUPPORTED_TICKERS

if not ticker_choices:
    ticker_choices = SUPPORTED_TICKERS

manifest_args = manifest.get("args") if isinstance(manifest, dict) else None
manifest_fallback: str | None = None
if isinstance(manifest_args, dict):
    manifest_tickers = manifest_args.get("tickers")
    if isinstance(manifest_tickers, list) and manifest_tickers:
        manifest_fallback = str(manifest_tickers[0])

preferred = prefer_ticker(ticker_choices, fallback=manifest_fallback)
selected_ticker = st.sidebar.selectbox(
    "Ticker to display",
    ticker_choices,
    index=ticker_choices.index(preferred),
)
st.session_state["selected_ticker"] = selected_ticker

overview_tab, data_tab, guide_tab = st.tabs(["Overview", "Data Tables", "How To Read"])

with overview_tab:
    st.subheader("Run Overview")
    st.caption(f"Displaying one ticker only: {selected_ticker}")

    if selected_run is None:
        st.info("No run selected yet. Run a ticker scan from the sidebar to populate this view.")
    else:
        snapshot_raw = load_csv(str(selected_run / "current_rsi_snapshot.csv"))
        events_raw = load_csv(str(selected_run / "events_first_touch.csv"))
        forward_raw = load_csv(str(selected_run / "forward_returns_summary.csv"))
        leaps_summary_raw = load_csv(str(selected_run / "leaps_summary.csv"))

        snapshot_df = filter_for_ticker(snapshot_raw, selected_ticker)
        events_df = filter_for_ticker(events_raw, selected_ticker)
        forward_df = filter_for_ticker(forward_raw, selected_ticker)
        leaps_summary_df = filter_for_ticker(leaps_summary_raw, selected_ticker)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ticker", selected_ticker)
        c2.metric("First-touch events", len(events_df))
        c3.metric("Forward summary rows", len(forward_df))
        c4.metric("LEAPS summary rows", len(leaps_summary_df))

        st.subheader("Current RSI Snapshot")
        if snapshot_df.empty:
            st.info("No snapshot rows for this ticker in the selected run.")
        else:
            st.dataframe(snapshot_df, use_container_width=True)

        run_tickers = set(snapshot_raw["ticker"].dropna().astype(str).str.upper()) if "ticker" in snapshot_raw else set()
        single_ticker_report = len(run_tickers) <= 1

        with st.expander("View report.md", expanded=False):
            if single_ticker_report:
                render_report(selected_run)
            else:
                st.info(
                    "report.md is run-level and may include multiple tickers. "
                    "Use single-ticker runs from the sidebar for ticker-specific reports."
                )

with data_tab:
    if selected_run is None:
        st.info("No run selected yet. Run a ticker scan from the sidebar to populate data tables.")
    else:
        selected_table = st.selectbox("Choose a table", TABLE_FILES)
        render_data_table(selected_run, selected_table, selected_ticker)

with guide_tab:
    st.subheader("How To Read This Dashboard")
    st.markdown(
        """
Use this order when reviewing a run:

1. **Current snapshot**: check if the selected ticker is below your RSI trigger and whether it's a first-touch week.
2. **Events + frequency**: understand how often first-touch and oversold clusters happen for that ticker.
3. **Forward returns**: inspect underlying outcomes after each signal horizon.
4. **LEAPS summary**: compare contract/exit/IV assumptions before looking at raw trades.
5. **Raw LEAPS trades**: inspect edge cases and exits (`exit_reason`) for scenario-level detail.
        """
    )

    st.subheader("RSI Periods vs Trigger")
    st.markdown(
        """
- `RSI(10)` means RSI is computed from the last **10 weekly bars**.
- `RSI(14)` means RSI is computed from the last **14 weekly bars**.
- `RSI(21)` means RSI is computed from the last **21 weekly bars**.
- The trigger line (default **RSI < 30**) is separate from the period and can be applied to any RSI period.
- Shorter periods (10) react faster and usually trigger more often; longer periods (14, 21) are smoother and trigger less often.

In this project, RSI is calculated on **weekly** closes, so `RSI < 30` means weekly RSI is below 30.
        """
    )

    st.subheader("How To Read report.md")
    st.markdown(
        """
`report.md` is a compact run summary:

- **Current RSI Snapshot**: immediate watchlist status.
- **Forward Returns (head)**: first slice of horizon stats from the full CSV.
- **LEAPS Summary (head)**: first slice of grouped LEAPS outcomes from the full CSV.

Use `report.md` for quick review, then use the full CSV tables in this dashboard for complete analysis.
        """
    )

    st.subheader("Column Guide")
    for filename, mapping in COLUMN_GUIDE.items():
        with st.expander(filename, expanded=False):
            guide_df = pd.DataFrame(
                [{"column": col, "meaning": meaning} for col, meaning in mapping.items()]
            )
            st.dataframe(guide_df, use_container_width=True, hide_index=True)

    st.subheader("Run Folder Structure")
    st.code(
        """outputs/
  YYYY-MM-DD/
    HHMMSS/
      current_rsi_snapshot.csv
      events_first_touch.csv
      frequency_summary.csv
      forward_returns_summary.csv
      leaps_trades.csv
      leaps_summary.csv
      report.md
      run_manifest.json
  latest_run.txt
""",
        language="text",
    )
