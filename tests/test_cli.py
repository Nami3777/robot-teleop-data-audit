from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from helpers import make_episode_frame, write_parquet

ROOT = Path(__file__).resolve().parents[1]


def run_cli(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "src" / script), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_synthetic_audit_cli_succeeds():
    result = run_cli("audit_dataset.py", "--synthetic", "--output-prefix", "cli_synth")
    assert result.returncode == 0, result.stderr
    report = (ROOT / "reports" / "cli_synth.md").read_text(encoding="utf-8")
    assert "synthetic/teleop_debug" in report
    assert "pass" in report
    csv_text = (ROOT / "reports" / "cli_synth.csv").read_text(encoding="utf-8")
    assert "missing_values" in csv_text
    assert "repeated_or_stuck_action" in csv_text


def test_missing_dataset_cli_exits_nonzero():
    result = run_cli("audit_dataset.py", "--dataset", "/tmp/missing-teleop-audit.parquet")
    assert result.returncode != 0
    assert "does not exist" in result.stderr
    assert "synthetic" not in result.stdout.lower()


def test_unknown_huggingface_dataset_cli_exits_nonzero():
    result = run_cli(
        "audit_dataset.py",
        "--dataset",
        "nami3777/definitely-not-a-real-teleop-dataset",
    )
    assert result.returncode != 0
    assert "error:" in result.stderr
    assert "synthetic" not in result.stdout.lower()


def test_local_parquet_cli_and_max_episodes(tmp_path: Path):
    frame = make_episode_frame({0: 12, 1: 15, 2: 11})
    path = write_parquet(frame, tmp_path / "local.parquet")
    result = run_cli(
        "audit_dataset.py",
        "--dataset",
        str(path),
        "--max-episodes",
        "2",
        "--output-prefix",
        "cli_local",
    )
    assert result.returncode == 0, result.stderr
    report = (ROOT / "reports" / "cli_local.md").read_text(encoding="utf-8")
    assert "Total episodes inspected: `2`" in report
    assert "Total frames inspected: `27`" in report
    csv_rows = (ROOT / "reports" / "cli_local.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_rows) == 3  # header + 2 episodes


def test_schema_cli_synthetic():
    result = run_cli("load_dataset.py", "--synthetic")
    assert result.returncode == 0, result.stderr
    assert "Episode column: episode_index" in result.stdout
    assert (ROOT / "reports" / "schema_summary.md").exists()


def test_torch_dataset_cli_filters_to_pass():
    pytest.importorskip("torch")
    result = run_cli("torch_dataset.py", "--synthetic")
    assert result.returncode == 0, result.stderr
    assert "Included statuses: pass" in result.stdout
    assert "Examples in PyTorch Dataset:" in result.stdout
    # Synthetic pass episode has 30 frames; flagged/review episodes must be excluded.
    assert "Examples in PyTorch Dataset: 30" in result.stdout
    assert "Episodes kept: 1 of 6" in result.stdout


def test_torch_dataset_cli_can_include_review():
    pytest.importorskip("torch")
    result = run_cli("torch_dataset.py", "--synthetic", "--include-status", "pass,review")
    assert result.returncode == 0, result.stderr
    assert "Episodes kept: 2 of 6" in result.stdout


def test_audit_help_lists_calibrated_flags():
    result = run_cli("audit_dataset.py", "--help")
    assert result.returncode == 0
    assert "--synthetic" in result.stdout
    assert "--dataset" in result.stdout
    assert "--max-episodes" in result.stdout
    assert "--stuck-action-delta" in result.stdout
    assert "--stuck-action-frames" in result.stdout
    assert "--max-rows" not in result.stdout
    assert "--use-synthetic" not in result.stdout
