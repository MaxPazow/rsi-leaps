from datetime import datetime
from pathlib import Path

from rsi_tracker.cli import build_run_directory


def test_build_run_directory_uses_dated_structure_by_default():
    root = Path("outputs")
    now = datetime(2026, 2, 14, 9, 30, 45)

    run_dir = build_run_directory(root, now=now)

    assert run_dir == Path("outputs/2026-02-14/093045")


def test_build_run_directory_honors_custom_run_id():
    root = Path("outputs")
    now = datetime(2026, 2, 14, 9, 30, 45)

    run_dir = build_run_directory(root, run_id="weekly-check-v1", now=now)

    assert run_dir == Path("outputs/2026-02-14/weekly-check-v1")


def test_build_run_directory_flat_output_mode():
    root = Path("outputs")
    now = datetime(2026, 2, 14, 9, 30, 45)

    run_dir = build_run_directory(root, run_id="ignored", flat_output=True, now=now)

    assert run_dir == Path("outputs")
