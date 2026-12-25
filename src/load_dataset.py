"""Inspect teleoperation dataset schema before running an audit."""

from __future__ import annotations

from teleop_data import (
    DataLoadError,
    detect_schema,
    exit_with_error,
    load_from_args,
    markdown_table,
    parse_source_args,
    reports_dir,
)


def main() -> None:
    args = parse_source_args("Inspect teleoperation dataset schema and detected columns.")
    try:
        loaded = load_from_args(args)
    except DataLoadError as exc:
        exit_with_error(exc)

    frame = loaded.frame
    schema = detect_schema(frame)

    print(f"Dataset: {loaded.name}")
    print(f"Source: {loaded.source}")
    print(f"Rows: {len(frame)}")
    print(f"Columns: {len(frame.columns)}")
    print(f"Episode column: {schema['episode_col']}")
    print(f"Timestamp column: {schema['timestamp_col']}")
    print(f"Action column: {schema['action_col']}")
    print(f"Task column: {schema['task_col']}")
    print(f"Observation-like columns: {schema['observation_cols'][:10]}")
    for note in loaded.notes:
        print(f"Note: {note}")

    sample_rows = frame.head(3).astype(str).to_dict(orient="records")
    report = [
        "# Schema Summary",
        "",
        f"Dataset: `{loaded.name}`",
        f"Source: `{loaded.source}`",
        f"Rows inspected: `{len(frame)}`",
        f"Column count: `{len(frame.columns)}`",
        "",
        "## Detected Schema",
        "",
        f"- Episode column: `{schema['episode_col']}`",
        f"- Timestamp column: `{schema['timestamp_col']}`",
        f"- Action column: `{schema['action_col']}`",
        f"- Task column: `{schema['task_col']}`",
        f"- Observation-like columns: `{schema['observation_cols'][:10]}`",
        "",
        "## Loader Notes",
        "",
        *[f"- {note}" for note in loaded.notes],
        "",
        "## Sample Rows",
        "",
        markdown_table(sample_rows),
        "",
        "Schema inspection confirms where episodes, observations, actions, timestamps, "
        "and task labels live before episode triage.",
        "",
    ]

    output_path = reports_dir() / "schema_summary.md"
    output_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
