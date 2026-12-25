from __future__ import annotations

import pandas as pd
import pytest

from audit_dataset import audit
from helpers import make_episode_frame
from teleop_data import DataLoadError
from torch_dataset import filter_frames_by_status, parse_include_status


def test_default_filter_keeps_only_pass_episodes():
    frame = make_episode_frame({0: 8, 1: 20, 2: 22})
    episode_audit, _missing, _summary = audit(frame, min_episode_frames=10)
    filtered = filter_frames_by_status(frame, episode_audit, ["pass"])
    assert set(filtered["episode_index"]) == {1, 2}
    assert set(episode_audit.loc[episode_audit["episode_id"] == 0, "status"]) == {"flag"}
    assert len(filtered) == 42


def test_include_status_can_keep_review_episodes():
    frame = make_episode_frame({0: 30, 1: 20}, stuck={0: (4, 16)})
    episode_audit, _missing, _summary = audit(frame, min_episode_frames=10)
    pass_only = filter_frames_by_status(frame, episode_audit, ["pass"])
    with_review = filter_frames_by_status(frame, episode_audit, ["pass", "review"])
    assert set(pass_only["episode_index"]) == {1}
    assert set(with_review["episode_index"]) == {0, 1}


def test_unknown_status_fails():
    with pytest.raises(DataLoadError, match="Unknown status"):
        parse_include_status("pass,clean")


def test_filter_requires_episode_column():
    frame = pd.DataFrame({"action": [[0.0, 1.0], [0.1, 1.1]]})
    episode_audit = pd.DataFrame({"episode_id": [0], "status": ["pass"]})
    with pytest.raises(DataLoadError, match="episode column"):
        filter_frames_by_status(frame, episode_audit, ["pass"])
