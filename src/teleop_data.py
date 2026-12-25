"""Shared loading, schema detection, and CLI helpers for teleoperation audits."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_DATASET = "lerobot/pusht"
EPISODE_COLUMN_CANDIDATES = ("episode_index", "episode_id", "episode", "index.episode")
TIMESTAMP_COLUMN_CANDIDATES = ("timestamp", "timestamps", "time", "frame.timestamp")
ACTION_COLUMN_CANDIDATES = ("action", "actions")
TASK_COLUMN_CANDIDATES = ("task", "task_index", "task_label")
FRAME_INDEX_COLUMN_CANDIDATES = ("frame_index", "frame_id", "index")


class DataLoadError(RuntimeError):
    """Raised when a requested dataset cannot be loaded."""


@dataclass
class LoadedTeleopData:
    name: str
    frame: pd.DataFrame
    source: str
    notes: list[str] = field(default_factory=list)


def reports_dir() -> Path:
    path = Path(__file__).resolve().parents[1] / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Hugging Face dataset id (for example lerobot/pusht) or a local "
            "path to a .parquet/.csv file or a LeRobot-style directory. "
            f"Default: {DEFAULT_DATASET}."
        ),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Load the built-in synthetic episodes. Required for offline demo runs.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help=(
            "Keep only the first N complete episodes after sorting by episode id. "
            "Episodes are never truncated mid-trajectory."
        ),
    )


def parse_source_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    add_source_arguments(parser)
    return parser.parse_args()


def load_from_args(args: argparse.Namespace) -> LoadedTeleopData:
    if args.synthetic and args.dataset is not None:
        raise DataLoadError("Pass either --synthetic or --dataset, not both.")
    if args.max_episodes is not None and args.max_episodes < 1:
        raise DataLoadError("--max-episodes must be >= 1.")

    if args.synthetic:
        loaded = load_synthetic_data()
    else:
        loaded = load_dataset_source(args.dataset or DEFAULT_DATASET)

    loaded.frame = prepare_frame(loaded.frame, max_episodes=args.max_episodes)
    loaded.notes.append(
        f"Rows loaded: {len(loaded.frame)}; episodes: {_episode_count(loaded.frame)}."
    )
    if args.max_episodes is not None:
        loaded.notes.append(
            f"Kept the first {args.max_episodes} complete episode(s); "
            "no episode was truncated mid-trajectory."
        )
    return loaded


def load_dataset_source(source: str) -> LoadedTeleopData:
    path = Path(source).expanduser()
    if path.exists():
        return load_local_path(path)
    if _looks_like_filesystem_path(source):
        raise DataLoadError(f"Local dataset path does not exist: {source}")
    return load_huggingface_dataset(source)


def load_huggingface_dataset(dataset_id: str) -> LoadedTeleopData:
    try:
        from datasets import DatasetDict, load_dataset
    except ImportError as exc:
        raise DataLoadError(
            "The 'datasets' package is required to load Hugging Face datasets. "
            "Install dependencies with: pip install -r requirements.txt. "
            "For an offline demo, pass --synthetic."
        ) from exc

    try:
        dataset = load_dataset(dataset_id)
    except Exception as exc:  # noqa: BLE001 - surface the loader failure to the caller.
        raise DataLoadError(
            f"Could not load Hugging Face dataset '{dataset_id}': {exc}"
        ) from exc

    notes = [f"Loaded Hugging Face dataset '{dataset_id}'."]
    if isinstance(dataset, DatasetDict):
        if "train" in dataset:
            split_name = "train"
        else:
            split_name = next(iter(dataset.keys()))
            notes.append(f"No 'train' split found; using split '{split_name}'.")
        table = dataset[split_name].to_pandas()
        notes.append(f"Split: {split_name}.")
    else:
        table = dataset.to_pandas()

    if table.empty:
        raise DataLoadError(f"Hugging Face dataset '{dataset_id}' contains no rows.")
    return LoadedTeleopData(dataset_id, table, "huggingface", notes)


def load_local_path(path: Path) -> LoadedTeleopData:
    path = path.resolve()
    if path.is_file():
        frame = read_table_file(path)
        notes = [f"Loaded local file '{path}'."]
        return LoadedTeleopData(str(path), frame, "local_file", notes)

    if not path.is_dir():
        raise DataLoadError(f"Unsupported local dataset path: {path}")

    table_files = find_local_table_files(path)
    frames = [read_table_file(file_path) for file_path in table_files]
    frame = pd.concat(frames, ignore_index=True)
    notes = [
        f"Loaded {len(table_files)} local table file(s) from '{path}'.",
        "Table files: " + ", ".join(str(item.relative_to(path)) for item in table_files[:8])
        + (" ..." if len(table_files) > 8 else ""),
    ]
    return LoadedTeleopData(str(path), frame, "local_directory", notes)


def find_local_table_files(directory: Path) -> list[Path]:
    data_dir = directory / "data"
    search_root = data_dir if data_dir.is_dir() else directory
    parquet_files = sorted(
        path for path in search_root.rglob("*.parquet") if path.is_file()
    )
    csv_files = sorted(path for path in search_root.rglob("*.csv") if path.is_file())
    table_files = parquet_files or csv_files
    if not table_files:
        raise DataLoadError(
            f"No .parquet or .csv frame tables found under '{directory}'. "
            "Point --dataset at a LeRobot dataset root, a data/ directory, "
            "or a single table file."
        )
    return table_files


def read_table_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            frame = pd.read_parquet(path)
        elif suffix == ".csv":
            frame = pd.read_csv(path)
            frame = decode_serialized_list_columns(frame)
        else:
            raise DataLoadError(
                f"Unsupported file type '{suffix}' for {path}. "
                "Supported local files: .parquet, .csv."
            )
    except DataLoadError:
        raise
    except ImportError as exc:
        raise DataLoadError(
            f"Could not read '{path}': {exc}. "
            "Install parquet support with: pip install pyarrow"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - convert reader errors into load failures.
        raise DataLoadError(f"Could not read '{path}': {exc}") from exc

    if frame.empty:
        raise DataLoadError(f"Local table '{path}' contains no rows.")
    return frame


def decode_serialized_list_columns(frame: pd.DataFrame) -> pd.DataFrame:
    decoded = frame.copy()
    for column in decoded.columns:
        if pd.api.types.is_numeric_dtype(decoded[column]) or pd.api.types.is_bool_dtype(decoded[column]):
            continue
        decoded[column] = decoded[column].map(_maybe_parse_json_list)
    return decoded


def load_synthetic_data() -> LoadedTeleopData:
    """Build a small labeled dataset with known episode defects."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed=7)
    # Length, defect: short / timestamp gap / stuck hold / short / missing action / clean.
    episode_specs = [
        (8, "short"),
        (24, "timestamp_gap"),
        (36, "stuck_action"),
        (4, "short"),
        (28, "missing_action"),
        (30, "clean"),
    ]
    for episode_index, (length, defect) in enumerate(episode_specs):
        action = np.array([0.0, 0.0], dtype=float)
        for frame_index in range(length):
            if not (defect == "stuck_action" and 8 <= frame_index <= 19):
                action = action + rng.normal(0, 0.08, size=2)
            timestamp = frame_index * 0.1
            if defect == "timestamp_gap" and frame_index > 15:
                timestamp += 0.45
            action_value: Any = action.round(4).tolist()
            if defect == "missing_action" and frame_index in {5, 6}:
                action_value = None
            rows.append(
                {
                    "episode_index": episode_index,
                    "frame_index": frame_index,
                    "timestamp": timestamp,
                    "observation.state": rng.normal(0, 1, size=4).round(4).tolist(),
                    "action": action_value,
                    "task": "push target to goal",
                }
            )

    notes = [
        "Loaded synthetic episodes with labeled defects for offline verification.",
        "Synthetic mode is explicit: pass --synthetic. Public datasets are never substituted silently.",
    ]
    return LoadedTeleopData("synthetic/teleop_debug", pd.DataFrame(rows), "synthetic", notes)


def prepare_frame(frame: pd.DataFrame, max_episodes: int | None = None) -> pd.DataFrame:
    prepared = frame.copy()
    schema = detect_schema(prepared)
    episode_col = schema["episode_col"]
    frame_col = schema["frame_col"]

    sort_cols = [column for column in (episode_col, frame_col) if column]
    if sort_cols:
        prepared = prepared.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if max_episodes is None:
        return prepared
    if episode_col is None:
        raise DataLoadError("--max-episodes requires an episode column.")

    episode_ids = list(pd.unique(prepared[episode_col]))
    keep_ids = episode_ids[:max_episodes]
    limited = prepared[prepared[episode_col].isin(keep_ids)].reset_index(drop=True)
    if limited.empty:
        raise DataLoadError("No rows remain after applying --max-episodes.")
    return limited


def detect_schema(frame: pd.DataFrame) -> dict[str, Any]:
    columns = list(frame.columns)
    column_set = set(columns)
    episode_col = _first_present(EPISODE_COLUMN_CANDIDATES, column_set)
    timestamp_col = _first_present(TIMESTAMP_COLUMN_CANDIDATES, column_set)
    action_col = _first_present(ACTION_COLUMN_CANDIDATES, column_set)
    task_col = _first_present(TASK_COLUMN_CANDIDATES, column_set)
    frame_col = _first_present(FRAME_INDEX_COLUMN_CANDIDATES, column_set)
    observation_cols = [
        column
        for column in columns
        if any(fragment in column.lower() for fragment in ("observation", "obs", "state", "image"))
    ]
    return {
        "columns": columns,
        "episode_col": episode_col,
        "timestamp_col": timestamp_col,
        "action_col": action_col,
        "task_col": task_col,
        "frame_col": frame_col,
        "observation_cols": observation_cols,
    }


def values_to_numeric_matrix(values: pd.Series) -> np.ndarray:
    converted: list[np.ndarray] = []
    for value in values:
        converted.append(_value_to_numeric_vector(value))

    width = max((len(item) for item in converted), default=0)
    if width == 0:
        return np.empty((len(converted), 0))

    matrix = np.full((len(converted), width), np.nan, dtype=float)
    for index, array in enumerate(converted):
        matrix[index, : len(array)] = array
    return matrix


def cell_is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return True
    if isinstance(value, (list, tuple, np.ndarray)):
        vector = _value_to_numeric_vector(value)
        return vector.size == 0 or not np.isfinite(vector).all()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def count_missing(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for column in frame.columns:
        missing = int(sum(cell_is_missing(value) for value in frame[column]))
        if missing:
            rows.append({"column": column, "missing_count": missing})
    return rows


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No rows._"
    columns = list(rows[0].keys())
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def exit_with_error(exc: Exception) -> None:
    print(f"error: {exc}", file=sys.stderr)
    raise SystemExit(1)


def _episode_count(frame: pd.DataFrame) -> int:
    episode_col = detect_schema(frame)["episode_col"]
    if episode_col is None:
        return 1 if len(frame) else 0
    return int(frame[episode_col].nunique(dropna=True))


def _looks_like_filesystem_path(source: str) -> bool:
    path = Path(source)
    return (
        source.startswith((".", "/", "~"))
        or path.suffix.lower() in {".parquet", ".csv", ".json"}
        or "\\" in source
    )


def _first_present(candidates: Iterable[str], column_set: set[str]) -> str | None:
    return next((name for name in candidates if name in column_set), None)


def _value_to_numeric_vector(value: Any) -> np.ndarray:
    if cell_is_missing_shallow(value):
        return np.array([], dtype=float)
    if isinstance(value, np.ndarray):
        try:
            return value.astype(float, copy=False).reshape(-1)
        except (TypeError, ValueError):
            return np.array([], dtype=float)
    if isinstance(value, (list, tuple)):
        try:
            return np.array(value, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return np.array([], dtype=float)
    try:
        return np.array([float(value)], dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def cell_is_missing_shallow(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return True
    try:
        return bool(pd.isna(value)) and not isinstance(value, (list, tuple, np.ndarray))
    except (TypeError, ValueError):
        return False


def _maybe_parse_json_list(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return value
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return value
    return parsed if isinstance(parsed, list) else value
