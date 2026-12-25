from __future__ import annotations

from audit_dataset import audit, longest_stuck_action_run, timestamp_gap_count
from helpers import make_episode_frame
from teleop_data import values_to_numeric_matrix
import numpy as np
import pandas as pd


def test_short_episode_and_complete_lengths():
    frame = make_episode_frame({0: 8, 1: 40})
    episode_audit, _missing, summary = audit(frame, min_episode_frames=10)
    by_id = episode_audit.set_index("episode_id")
    assert by_id.loc[0, "status"] == "flag"
    assert "short_episode" in by_id.loc[0, "flags"]
    assert by_id.loc[1, "frame_count"] == 40
    assert by_id.loc[1, "status"] == "pass"
    assert summary["frame_count"] == 48


def test_timestamp_gap_detection():
    frame = make_episode_frame({0: 20}, timestamp_gap_after={0: 10})
    episode_audit, _missing, _summary = audit(frame, min_episode_frames=10)
    row = episode_audit.iloc[0]
    assert row["timestamp_gap_count"] >= 1
    assert "timestamp_gap" in row["flags"]
    assert row["status"] == "flag"


def test_timestamp_gap_count_ignores_regular_spacing():
    values = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4])
    assert timestamp_gap_count(values) == 0


def test_missing_action_fields_are_flagged():
    frame = make_episode_frame({0: 16}, missing_action_frames={0: [3, 4]})
    episode_audit, missing_rows, _summary = audit(frame, min_episode_frames=10)
    row = episode_audit.iloc[0]
    assert row["missing_value_count"] == 2
    assert "missing_values" in row["flags"]
    assert row["status"] == "flag"
    assert any(item["column"] == "action" and item["missing_count"] == 2 for item in missing_rows)


def test_stuck_action_requires_calibrated_duration():
    # 6-frame hold: typical of brief PushT pauses, below the default 10-frame duration.
    short_hold = make_episode_frame({0: 24}, stuck={0: (5, 10)})
    short_audit, _missing, _summary = audit(short_hold, min_episode_frames=10)
    assert short_audit.iloc[0]["longest_stuck_action_run"] == 6
    assert short_audit.iloc[0]["status"] == "pass"

    long_hold = make_episode_frame({0: 30}, stuck={0: (5, 16)})
    long_audit, _missing, _summary = audit(long_hold, min_episode_frames=10)
    assert long_audit.iloc[0]["longest_stuck_action_run"] >= 10
    assert "repeated_or_stuck_action" in long_audit.iloc[0]["flags"]
    assert long_audit.iloc[0]["status"] == "review"


def test_stuck_action_delta_threshold_is_configurable():
    actions = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.4, 0.0]], dtype=float)
    assert longest_stuck_action_run(actions, delta_threshold=1e-3) == 3
    moving = np.array([[0.0, 0.0], [0.05, 0.0], [0.10, 0.0], [0.15, 0.0]], dtype=float)
    assert longest_stuck_action_run(moving, delta_threshold=1e-3) == 0
    assert longest_stuck_action_run(moving, delta_threshold=0.1) == 4


def test_pusht_like_integer_actions_do_not_use_float_noise_as_motion():
    frame = make_episode_frame({0: 12})
    matrix = values_to_numeric_matrix(frame["action"])
    run = longest_stuck_action_run(matrix, delta_threshold=1e-3)
    assert run < 10
