"""Optional PyTorch bridge that yields frames from audited episodes."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from audit_dataset import (
    DEFAULT_MIN_EPISODE_FRAMES,
    DEFAULT_STUCK_ACTION_DELTA,
    DEFAULT_STUCK_ACTION_FRAMES,
    audit,
)
from teleop_data import (
    DataLoadError,
    add_source_arguments,
    detect_schema,
    exit_with_error,
    load_from_args,
    values_to_numeric_matrix,
)

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError:
    torch = None
    DataLoader = object
    Dataset = object


VALID_STATUSES = ("pass", "review", "flag")


class TeleopFrameDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, observation_col: str | None, action_col: str | None):
        if observation_col is None:
            raise ValueError("No observation-like column found.")
        if action_col is None:
            raise ValueError("No action column found.")

        observations = values_to_numeric_matrix(frame[observation_col])
        actions = values_to_numeric_matrix(frame[action_col])
        if observations.shape[1] == 0:
            raise ValueError(f"Observation column {observation_col} could not be converted to numeric values.")
        if actions.shape[1] == 0:
            raise ValueError(f"Action column {action_col} could not be converted to numeric values.")

        valid_mask = np.isfinite(observations).all(axis=1) & np.isfinite(actions).all(axis=1)
        self.observations = torch.tensor(observations[valid_mask], dtype=torch.float32)
        self.actions = torch.tensor(actions[valid_mask], dtype=torch.float32)
        self.observation_col = observation_col
        self.action_col = action_col
        self.kept_frames = int(valid_mask.sum())
        self.dropped_invalid_frames = int((~valid_mask).sum())

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "observation": self.observations[index],
            "action": self.actions[index],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load audited teleoperation frames into a PyTorch DataLoader."
    )
    add_source_arguments(parser)
    parser.add_argument(
        "--include-status",
        default="pass",
        help="Comma-separated audit statuses to keep. Default: pass.",
    )
    parser.add_argument(
        "--audit-csv",
        default=None,
        help="Optional audit CSV from audit_dataset.py. If omitted, the audit is run in-process.",
    )
    parser.add_argument(
        "--min-episode-frames",
        type=int,
        default=DEFAULT_MIN_EPISODE_FRAMES,
        help="Minimum episode length used when the audit is run in-process.",
    )
    parser.add_argument(
        "--stuck-action-delta",
        type=float,
        default=DEFAULT_STUCK_ACTION_DELTA,
        help="Stuck-action delta used when the audit is run in-process.",
    )
    parser.add_argument(
        "--stuck-action-frames",
        type=int,
        default=DEFAULT_STUCK_ACTION_FRAMES,
        help="Stuck-action duration used when the audit is run in-process.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="DataLoader batch size.")
    return parser.parse_args()


def parse_include_status(raw: str) -> list[str]:
    statuses = [item.strip() for item in raw.split(",") if item.strip()]
    if not statuses:
        raise DataLoadError("--include-status must name at least one status.")
    unknown = [status for status in statuses if status not in VALID_STATUSES]
    if unknown:
        raise DataLoadError(
            f"Unknown status in --include-status: {', '.join(unknown)}. "
            f"Valid values: {', '.join(VALID_STATUSES)}."
        )
    return statuses


def filter_frames_by_status(
    frame: pd.DataFrame,
    episode_audit: pd.DataFrame,
    include_status: list[str],
) -> pd.DataFrame:
    schema = detect_schema(frame)
    episode_col = schema["episode_col"]
    if episode_col is None:
        raise DataLoadError("Cannot filter by audit status without an episode column.")
    if "episode_id" not in episode_audit.columns or "status" not in episode_audit.columns:
        raise DataLoadError("Audit table must contain episode_id and status columns.")

    allowed_ids = set(episode_audit.loc[episode_audit["status"].isin(include_status), "episode_id"])
    filtered = frame[frame[episode_col].isin(allowed_ids)].reset_index(drop=True)
    return filtered


def load_or_run_audit(
    frame: pd.DataFrame,
    audit_csv: str | None,
    min_episode_frames: int,
    stuck_action_delta: float,
    stuck_action_frames: int,
) -> pd.DataFrame:
    if audit_csv:
        try:
            episode_audit = pd.read_csv(audit_csv)
        except Exception as exc:  # noqa: BLE001 - convert reader errors into load failures.
            raise DataLoadError(f"Could not read audit CSV '{audit_csv}': {exc}") from exc
        return episode_audit
    episode_audit, _missing, _summary = audit(
        frame,
        min_episode_frames=min_episode_frames,
        stuck_action_delta=stuck_action_delta,
        stuck_action_frames=stuck_action_frames,
    )
    return episode_audit


def first_numeric_observation_column(frame: pd.DataFrame, columns: list[str]) -> str | None:
    for column in columns:
        matrix = values_to_numeric_matrix(frame[column].head(20))
        if matrix.shape[1] > 0 and np.isfinite(matrix).any():
            return column
    return None


def main() -> None:
    if torch is None:
        raise SystemExit(
            "PyTorch is required for src/torch_dataset.py. "
            "Install optional dependencies with: pip install -r requirements-optional.txt"
        )

    args = parse_args()
    try:
        include_status = parse_include_status(args.include_status)
        loaded = load_from_args(args)
        episode_audit = load_or_run_audit(
            loaded.frame,
            args.audit_csv,
            args.min_episode_frames,
            args.stuck_action_delta,
            args.stuck_action_frames,
        )
        filtered = filter_frames_by_status(loaded.frame, episode_audit, include_status)
        if filtered.empty:
            raise DataLoadError(
                "No frames remain after filtering to statuses: " + ",".join(include_status)
            )

        schema = detect_schema(filtered)
        observation_col = first_numeric_observation_column(filtered, schema["observation_cols"])
        dataset = TeleopFrameDataset(filtered, observation_col, schema["action_col"])
        if len(dataset) == 0:
            raise DataLoadError("All remaining frames were dropped because observations or actions were non-finite.")
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        batch = next(iter(loader))
    except (DataLoadError, ValueError) as exc:
        exit_with_error(exc)

    kept_episodes = int(episode_audit["status"].isin(include_status).sum())
    print(f"Dataset: {loaded.name}")
    print(f"Source: {loaded.source}")
    print(f"Included statuses: {','.join(include_status)}")
    print(f"Episodes kept: {kept_episodes} of {len(episode_audit)}")
    print(f"Frames before status filter: {len(loaded.frame)}")
    print(f"Frames after status filter: {len(filtered)}")
    print(f"Observation column: {dataset.observation_col}")
    print(f"Action column: {dataset.action_col}")
    print(f"Examples in PyTorch Dataset: {len(dataset)}")
    print(f"Observation batch shape: {tuple(batch['observation'].shape)}")
    print(f"Action batch shape: {tuple(batch['action'].shape)}")
    for note in loaded.notes:
        print(f"Note: {note}")


if __name__ == "__main__":
    main()
