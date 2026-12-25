from __future__ import annotations

from pathlib import Path

import pandas as pd


def make_episode_frame(
    episode_lengths: dict[int, int],
    action_dim: int = 2,
    stuck: dict[int, tuple[int, int]] | None = None,
    timestamp_gap_after: dict[int, int] | None = None,
    missing_action_frames: dict[int, list[int]] | None = None,
) -> pd.DataFrame:
    stuck = stuck or {}
    timestamp_gap_after = timestamp_gap_after or {}
    missing_action_frames = missing_action_frames or {}
    rows = []
    for episode_id, length in episode_lengths.items():
        action = [0.0] * action_dim
        freeze_start, freeze_end = stuck.get(episode_id, (-1, -1))
        for frame_index in range(length):
            if freeze_start <= frame_index <= freeze_end:
                if frame_index == freeze_start:
                    action = [value + 1.0 for value in action]
            else:
                action = [value + 0.2 + 0.01 * frame_index for value in action]
            timestamp = frame_index * 0.1
            gap_after = timestamp_gap_after.get(episode_id)
            if gap_after is not None and frame_index > gap_after:
                timestamp += 0.5
            action_value = None if frame_index in missing_action_frames.get(episode_id, []) else list(action)
            rows.append(
                {
                    "episode_index": episode_id,
                    "frame_index": frame_index,
                    "timestamp": timestamp,
                    "observation.state": [float(episode_id), float(frame_index)],
                    "action": action_value,
                }
            )
    return pd.DataFrame(rows)


def write_parquet(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path
