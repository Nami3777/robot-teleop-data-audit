"""Pre-training episode triage for teleoperation datasets."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from teleop_data import (
    DataLoadError,
    add_source_arguments,
    cell_is_missing,
    count_missing,
    detect_schema,
    exit_with_error,
    load_from_args,
    markdown_table,
    reports_dir,
    values_to_numeric_matrix,
)


DEFAULT_MIN_EPISODE_FRAMES = 10
DEFAULT_STUCK_ACTION_DELTA = 1e-3
DEFAULT_STUCK_ACTION_FRAMES = 10
LONG_EPISODE_FACTOR = 2.0
TIMESTAMP_GAP_FACTOR = 3.0

FLAG_DESCRIPTIONS: dict[str, str] = {
    "short_episode": (
        "Possible aborted attempt or incomplete task. "
        "Verify against minimum task SOP before including in training."
    ),
    "long_episode": (
        "Unusual execution time. "
        "Check for operator uncertainty, task interruption, or inconsistent segmentation."
    ),
    "repeated_or_stuck_action": (
        "Near-stationary action sequence longer than a brief operator hold. "
        "These segments add low-information frames that a policy can overfit on."
    ),
    "timestamp_gap": (
        "Logging interruption or sensor handoff gap detected. "
        "Data integrity in this window is uncertain; prefer re-collection."
    ),
    "missing_values": (
        "One or more required fields are missing or non-finite in this episode. "
        "Do not train on incomplete observation or action rows."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit teleoperation episodes before they enter a training queue."
    )
    add_source_arguments(parser)
    parser.add_argument(
        "--min-episode-frames",
        type=int,
        default=DEFAULT_MIN_EPISODE_FRAMES,
        help=(
            "Minimum frames for a valid episode. "
            "Set to the task's minimum expected demonstration length. "
            f"Default: {DEFAULT_MIN_EPISODE_FRAMES}."
        ),
    )
    parser.add_argument(
        "--stuck-action-delta",
        type=float,
        default=DEFAULT_STUCK_ACTION_DELTA,
        help=(
            "Maximum L2 change between consecutive actions that still counts as "
            f"stationary. Default: {DEFAULT_STUCK_ACTION_DELTA}."
        ),
    )
    parser.add_argument(
        "--stuck-action-frames",
        type=int,
        default=DEFAULT_STUCK_ACTION_FRAMES,
        help=(
            "Consecutive stationary frames required to flag a stuck action. "
            f"Default: {DEFAULT_STUCK_ACTION_FRAMES}."
        ),
    )
    parser.add_argument(
        "--output-prefix",
        default="audit_summary",
        help="Prefix for generated report files under reports/.",
    )
    return parser.parse_args()


def longest_stuck_action_run(actions: np.ndarray, delta_threshold: float) -> int:
    if len(actions) < 2 or actions.shape[1] == 0:
        return 0
    finite_rows = np.isfinite(actions).all(axis=1)
    longest = 0
    current = 0
    for index in range(1, len(actions)):
        if not (finite_rows[index] and finite_rows[index - 1]):
            current = 0
            continue
        delta = float(np.linalg.norm(actions[index] - actions[index - 1]))
        if np.isfinite(delta) and delta <= delta_threshold:
            current += 1
            longest = max(longest, current + 1)
        else:
            current = 0
    return longest


def timestamp_gap_count(values: pd.Series, gap_factor: float = TIMESTAMP_GAP_FACTOR) -> int:
    timestamps = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(timestamps) < 3:
        return 0
    diffs = np.diff(timestamps)
    positive_diffs = diffs[diffs > 0]
    if len(positive_diffs) == 0:
        return 0
    median_gap = float(np.median(positive_diffs))
    if median_gap <= 0:
        return 0
    return int(np.sum(diffs > median_gap * gap_factor))


def episode_missing_count(episode: pd.DataFrame, columns: list[str]) -> int:
    missing = 0
    for column in columns:
        if column not in episode.columns:
            continue
        missing += int(sum(cell_is_missing(value) for value in episode[column]))
    return missing


def status_from_flags(flags: list[str]) -> str:
    if not flags:
        return "pass"
    integrity_flags = {"short_episode", "timestamp_gap", "missing_values"}
    return "flag" if integrity_flags & set(flags) else "review"


def audit(
    frame: pd.DataFrame,
    min_episode_frames: int = DEFAULT_MIN_EPISODE_FRAMES,
    stuck_action_delta: float = DEFAULT_STUCK_ACTION_DELTA,
    stuck_action_frames: int = DEFAULT_STUCK_ACTION_FRAMES,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    schema = detect_schema(frame)
    episode_col = schema["episode_col"]
    timestamp_col = schema["timestamp_col"]
    action_col = schema["action_col"]
    required_cols = [
        column
        for column in (timestamp_col, action_col, *schema["observation_cols"])
        if column
    ]

    episodes = list(frame.groupby(episode_col, sort=True)) if episode_col else [("unknown_episode", frame)]
    lengths = [len(episode) for _episode_id, episode in episodes]
    median_length = float(np.median(lengths)) if lengths else 0.0
    long_threshold = max(min_episode_frames + 1, int(median_length * LONG_EPISODE_FACTOR))

    episode_rows: list[dict[str, Any]] = []
    for episode_id, episode in episodes:
        length = len(episode)
        action_run = 0
        if action_col:
            action_run = longest_stuck_action_run(
                values_to_numeric_matrix(episode[action_col]),
                delta_threshold=stuck_action_delta,
            )

        gap_count = timestamp_gap_count(episode[timestamp_col]) if timestamp_col else 0
        missing_count = episode_missing_count(episode, required_cols)

        flags: list[str] = []
        if length < min_episode_frames:
            flags.append("short_episode")
        if length > long_threshold:
            flags.append("long_episode")
        if action_run >= stuck_action_frames:
            flags.append("repeated_or_stuck_action")
        if gap_count:
            flags.append("timestamp_gap")
        if missing_count:
            flags.append("missing_values")

        episode_rows.append(
            {
                "episode_id": episode_id,
                "frame_count": length,
                "timestamp_gap_count": gap_count,
                "longest_stuck_action_run": action_run,
                "missing_value_count": missing_count,
                "status": status_from_flags(flags),
                "flags": ",".join(flags) if flags else "none",
            }
        )

    summary = {
        "episode_count": len(episode_rows),
        "frame_count": len(frame),
        "median_episode_length": median_length,
        "min_episode_frames": min_episode_frames,
        "long_episode_threshold": long_threshold,
        "stuck_action_delta": stuck_action_delta,
        "stuck_action_frames": stuck_action_frames,
        "episode_col": episode_col,
        "timestamp_col": timestamp_col,
        "action_col": action_col,
    }
    return pd.DataFrame(episode_rows), count_missing(frame), summary


def session_pattern_analysis(episode_audit: pd.DataFrame) -> list[dict[str, Any]]:
    """Flag-rate by episode-order quartile. Late clustering can indicate session drift."""
    if len(episode_audit) < 4:
        return []
    indexed = episode_audit.reset_index(drop=True)
    indexed["_quartile"] = pd.qcut(
        indexed.index,
        q=4,
        labels=["Q1 (earliest)", "Q2", "Q3", "Q4 (latest)"],
    )
    rows = []
    for label, group in indexed.groupby("_quartile", observed=True):
        flagged = int((group["flags"] != "none").sum())
        rows.append(
            {
                "session_quartile": str(label),
                "episodes": len(group),
                "flagged": flagged,
                "flag_rate": f"{flagged / len(group):.0%}",
            }
        )
    return rows


def write_audit_report(
    loaded_name: str,
    loaded_source: str,
    notes: list[str],
    episode_audit: pd.DataFrame,
    missing_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    output_prefix: str,
) -> tuple[Any, Any]:
    output_dir = reports_dir()
    csv_path = output_dir / f"{output_prefix}.csv"
    md_path = output_dir / f"{output_prefix}.md"
    episode_audit.to_csv(csv_path, index=False)

    pass_count = int((episode_audit["status"] == "pass").sum())
    review_count = int((episode_audit["status"] == "review").sum())
    flag_count = int((episode_audit["status"] == "flag").sum())
    flagged_rows = episode_audit[episode_audit["flags"] != "none"].to_dict(orient="records")
    session_rows = session_pattern_analysis(episode_audit)
    flag_legend = [f"- **{flag}**: {desc}" for flag, desc in FLAG_DESCRIPTIONS.items()]

    report = [
        "# Teleoperation Episode Audit Report",
        "",
        f"Report prefix: `{output_prefix}`",
        f"Dataset: `{loaded_name}`",
        f"Source: `{loaded_source}`",
        f"Minimum episode length threshold: `{summary['min_episode_frames']} frames`",
        f"Stuck-action delta: `{summary['stuck_action_delta']}`",
        f"Stuck-action consecutive frames: `{summary['stuck_action_frames']}`",
        "",
        "## Triage Summary",
        "",
        "| Status | Count | Action |",
        "|--------|-------|--------|",
        f"| pass | {pass_count} | Cleared for training queue |",
        f"| review | {review_count} | Human review recommended before training |",
        f"| flag | {flag_count} | Re-collect if possible; exclude from training |",
        "",
        f"Total episodes inspected: `{summary['episode_count']}`  ",
        f"Total frames inspected: `{summary['frame_count']}`  ",
        f"Median episode length: `{summary['median_episode_length']:.1f} frames`",
        "",
        "## Session Pattern",
        "",
        (
            "Flag distribution across the collection session by episode order. "
            "Clustering in Q3 or Q4 points to session degradation - operator fatigue, "
            "equipment wear, or a late interruption - rather than random quality variation."
        ),
        "",
        markdown_table(session_rows) if session_rows else "_Fewer than 4 episodes - session pattern analysis not available._",
        "",
        "## Flagged Episodes",
        "",
        "Episodes requiring action before entering the training queue:",
        "",
        markdown_table(flagged_rows) if flagged_rows else "_No flagged episodes._",
        "",
        "## Flag Reference",
        "",
        *flag_legend,
        "",
        "## Missing Values",
        "",
        "Fields with missing data across the full dataset:",
        "",
        markdown_table(missing_rows) if missing_rows else "_No missing values detected._",
        "",
        "## Detected Schema",
        "",
        f"- Episode column: `{summary['episode_col']}`",
        f"- Timestamp column: `{summary['timestamp_col']}`",
        f"- Action column: `{summary['action_col']}`",
        "",
        "## Loader Notes",
        "",
        *[f"- {note}" for note in notes],
        "",
        "## Threshold Reference",
        "",
        (
            f"- **Minimum episode length**: `{summary['min_episode_frames']} frames` - "
            "set via `--min-episode-frames`"
        ),
        (
            f"- **Long episode threshold**: `{summary['long_episode_threshold']} frames` - "
            f"computed as {LONG_EPISODE_FACTOR:.0f}x median episode length"
        ),
        (
            f"- **Timestamp gap**: flags inter-frame gaps larger than "
            f"{TIMESTAMP_GAP_FACTOR:.0f}x the median gap for that episode"
        ),
        (
            f"- **Stuck action run**: flags sequences of {summary['stuck_action_frames']}+ "
            f"frames with action delta <= {summary['stuck_action_delta']}"
        ),
    ]
    md_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    args = parse_args()
    try:
        if args.min_episode_frames < 1:
            raise DataLoadError("--min-episode-frames must be >= 1.")
        if args.stuck_action_delta < 0:
            raise DataLoadError("--stuck-action-delta must be >= 0.")
        if args.stuck_action_frames < 2:
            raise DataLoadError("--stuck-action-frames must be >= 2.")

        loaded = load_from_args(args)
        episode_audit, missing_rows, summary = audit(
            loaded.frame,
            min_episode_frames=args.min_episode_frames,
            stuck_action_delta=args.stuck_action_delta,
            stuck_action_frames=args.stuck_action_frames,
        )
        output_prefix = args.output_prefix.strip() or "audit_summary"
        csv_path, md_path = write_audit_report(
            loaded.name,
            loaded.source,
            loaded.notes,
            episode_audit,
            missing_rows,
            summary,
            output_prefix,
        )
    except DataLoadError as exc:
        exit_with_error(exc)

    pass_count = int((episode_audit["status"] == "pass").sum())
    review_count = int((episode_audit["status"] == "review").sum())
    flag_count = int((episode_audit["status"] == "flag").sum())

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print("\nTriage summary:")
    print(f"  pass:   {pass_count}")
    print(f"  review: {review_count}")
    print(f"  flag:   {flag_count}")
    print("\nSample episodes:")
    print(episode_audit.head().to_string(index=False))


if __name__ == "__main__":
    main()
