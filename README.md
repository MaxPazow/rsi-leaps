# RSI Weekly Tracker

A research harness for:

- Weekly RSI first-touch events (`RSI < 30` by default)
- Underlying forward returns from the next trading day (no lookahead)
- LEAPS proxy return simulation with expiry-safe exits

## Quick Start

```bash
python3 -m pip install -r requirements.txt
python3 rsi-leaps.py --tickers SPY QQQ --start 2008-01-01 --output-dir outputs
```

You can also run as a module:

```bash
python3 -m rsi_tracker --tickers SPY QQQ --start 2008-01-01 --output-dir outputs
```

By default, each run is written into a date/time folder so `outputs` stays clean:

```text
outputs/
  YYYY-MM-DD/
    HHMMSS/
      ...
  latest_run.txt
```

You can set your own run id:

```bash
python3 rsi-leaps.py --run-id weekly-check --output-dir outputs
```

You can force legacy flat output in a single folder:

```bash
python3 rsi-leaps.py --flat-output --output-dir outputs
```

## Dashboard

Start the local dashboard:

```bash
python3 -m streamlit run dashboard.py
```

The dashboard includes:

- Sidebar **Run scan** action (pick one ticker and execute from the UI)
- Run selector (organized by date/run folder)
- Single-ticker display filter (shows one ticker at a time)
- Overview metrics + snapshot table
- Data tables for each CSV output (filtered by selected ticker)
- Rendered `report.md`
- A full **How To Read** guide with column-by-column explanations and report interpretation tips

## Run Outputs

Each run folder writes:

- `current_rsi_snapshot.csv`
- `events_first_touch.csv`
- `frequency_summary.csv`
- `forward_returns_summary.csv`
- `leaps_trades.csv`
- `leaps_summary.csv`
- `report.md`
- `run_manifest.json`

## Key Method Choices

- Entry timing: signal at weekly close, execution on next bar/day.
- Option lifecycle: exits are capped at expiry; no post-expiry pricing.
- Price basis: non-dividend-adjusted close is used for option spot consistency with dividend yield (`q`) in Black-Scholes.
