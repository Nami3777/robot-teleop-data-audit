# Robot Teleoperation Data Audit

## Why I built this

Teleoperation collection is expensive. Operator time, robot time, and cell access are finite. Episodes that look usable in a folder listing can still be aborted attempts, logging gaps, frozen commands, or incomplete sensor rows. If those episodes enter the training queue, they waste GPU hours and can teach a policy the wrong behaviour: pausing at contact, copying a truncated trajectory, or fitting to a broken timestamp sequence.

This tool is a pre-training triage step. It inspects every episode, assigns `pass` / `review` / `flag`, and writes a report a robotics engineer can defend before anyone launches a training job. The public `lerobot/pusht` benchmark is the default real-data target because its episode layout matches common LeRobot tables. Synthetic episodes exist only for offline verification and are loaded only when `--synthetic` is passed.

## What it checks

For each episode:

- Is the trajectory long enough to be a complete task attempt?
- Is it unusually long relative to the rest of the session?
- Does the action stay nearly stationary longer than a brief operator hold?
- Are there timestamp gaps that indicate a logging interruption?
- Are observation, action, or timestamp fields missing or non-finite?

For the session:

- Are flagged episodes clustered late in collection order, which can indicate fatigue, drift, or a late interruption?

## How to run

```bash
pip install -r requirements.txt

# Full public PushT audit (downloads on first run)
python src/audit_dataset.py --dataset lerobot/pusht --output-prefix pusht_audit

# Same audit with a task-specific minimum length
python src/audit_dataset.py --dataset lerobot/pusht --min-episode-frames 40

# Local LeRobot parquet file or dataset root
python src/audit_dataset.py --dataset /path/to/file-000.parquet
python src/audit_dataset.py --dataset /path/to/lerobot_dataset_root

# Local CSV with JSON-encoded list columns
python src/audit_dataset.py --dataset /path/to/episodes.csv

# Keep only the first N complete episodes
python src/audit_dataset.py --dataset lerobot/pusht --max-episodes 3

# Offline synthetic verification
python src/audit_dataset.py --synthetic --output-prefix synthetic_audit

# Schema inspection
python src/load_dataset.py --dataset lerobot/pusht

# Optional PyTorch bridge: pass episodes only
pip install -r requirements-optional.txt
python src/audit_dataset.py --dataset lerobot/pusht --output-prefix pusht_audit
python src/torch_dataset.py --dataset lerobot/pusht --audit-csv reports/pusht_audit.csv
```

Default dataset: `lerobot/pusht`. Default reports: `reports/audit_summary.md` and `reports/audit_summary.csv`. `--output-prefix` keeps runs separate.

If a requested dataset cannot be loaded, or `datasets` is missing for a Hugging Face id, the process exits with status 1 and an error on stderr. Synthetic data is never substituted.

## Supported inputs

These paths are implemented and covered by tests or the dry-run commands in this README:

| Input | How to pass it |
|---|---|
| Hugging Face / LeRobot id | `--dataset lerobot/pusht` |
| Local parquet file | `--dataset /path/to/file.parquet` |
| Local LeRobot-style directory | `--dataset /path/to/dataset_root` (reads `data/**/*.parquet` when `data/` exists) |
| Local CSV file | `--dataset /path/to/episodes.csv` (JSON list strings such as `[233.0, 71.0]` are decoded) |
| Built-in synthetic episodes | `--synthetic` |

`--max-episodes N` keeps the first N complete episodes after sorting by episode id. Episodes are never sliced mid-trajectory.

## Triage status levels

| Status | Meaning | Recommended action |
|--------|---------|-------------------|
| `pass` | No quality issues detected | Include in training queue |
| `review` | Unusual length or prolonged stuck action | Human review before training |
| `flag` | Short episode, timestamp gap, or missing values | Re-collect if possible; exclude from training |

`src/torch_dataset.py` keeps `pass` episodes by default. Use `--include-status pass,review` to widen the set.

## Stuck-action calibration

Stuck-action detection uses two CLI flags:

- `--stuck-action-delta` (default `0.001`): maximum L2 change between consecutive actions that still counts as stationary
- `--stuck-action-frames` (default `10`): consecutive stationary frames required to raise `repeated_or_stuck_action`

These defaults were set from a full `lerobot/pusht` inspection (206 episodes, 25,650 frames, 10 fps, integer 2D actions in pixel-like coordinates):

| Measurement on `lerobot/pusht` | Value |
|---|---|
| Consecutive action delta, median | 8.06 |
| Consecutive action delta, 5th percentile | 1.0 |
| Smallest non-zero delta | 1.0 |
| Exact duplicate consecutive actions | 774 / 25,444 (3.04%) |
| Longest identical-action run | 8 frames (0.8 s) |
| Episodes with an identical-action run of 5+ frames | 12 / 206 |
| Episodes with an identical-action run of 10+ frames | 0 / 206 |

A delta of `1e-6` is numerically the same as exact equality on this dataset, because every non-zero step is at least 1.0. The duration is the part that matters. Holds of 5-8 frames are brief alignment pauses during PushT, not frozen logs. A 5-frame rule therefore flags ordinary stationary holds. The default of 10 frames sits above the longest hold observed on this benchmark (8 frames) and still catches a sustained freeze. `0.001` is above float noise and below the smallest real PushT step.

On the committed PushT run, the longest stuck-action run is 8 frames, so no episode is reviewed for stuck actions. Episode 174 is reviewed because it has 246 frames, above the long-episode threshold of 244 (`2 x` median length 122).

Calibrate both flags to the robot, control rate, and task SOP. A 10 Hz position command and a 50 Hz joint-velocity command do not share a useful absolute delta.

## Why minimum length still needs a task SOP

The default minimum episode length is 10 frames, a conservative floor. For a real task, set `--min-episode-frames` to the shortest demonstration that still completes the SOP:

- Pick-and-place: 40-60 frames
- Manipulation sequences: 80-120 frames
- UAV approach and land: 100-200 frames

On `lerobot/pusht`, the shortest episode is 49 frames, so `--min-episode-frames 40` does not change the triage counts. The old 5,000-row cap did: it cut episode 39 from 99 frames to 22 and then reported `short_episode`. The current loader keeps every frame of every loaded episode.

## Sample results

Real PushT report, generated with `python src/audit_dataset.py --dataset lerobot/pusht --output-prefix pusht_audit`:

| Status | Count |
|--------|-------|
| pass | 205 |
| review | 1 |
| flag | 0 |

206 episodes, 25,650 frames, median length 122. See `examples/pusht_audit.md`.

Synthetic report, generated with `python src/audit_dataset.py --synthetic --output-prefix synthetic_audit`:

| Status | Count |
|--------|-------|
| pass | 1 |
| review | 1 |
| flag | 4 |

6 labeled episodes covering short length, timestamp gap, stuck action, and missing actions. See `examples/synthetic_audit.md`.

## Cross-domain applicability

The checks apply to sequential operational data where episode quality determines downstream analysis quality:

| Check | Robotics | UAV / Flight Test | Aerospace Test | Autonomous Systems |
|---|---|---|---|---|
| Short episode | Aborted attempt, reset | Aborted test run | Incomplete test sequence | Truncated trajectory |
| Long episode | Operator uncertainty | Extended hold pattern | Off-nominal test duration | Unusual behaviour sequence |
| Timestamp gap | Logging interruption | Sensor dropout, datalink loss | Recording gap, sync failure | Perception dropout |
| Stuck action | Prolonged command freeze | Actuator hold, command freeze | Control surface saturation | Behaviour deadlock |
| Missing values | Sensor field drop | GPS/IMU loss | Instrument failure | Perception gap |

## Project layout

```text
robot-teleop-data-audit/
|
|-- src/
|   |-- teleop_data.py      Loading, schema detection, complete-episode limits
|   |-- audit_dataset.py    Episode triage: pass / review / flag + session pattern
|   |-- load_dataset.py     Schema inspection for a chosen dataset or local path
|   `-- torch_dataset.py    Optional PyTorch DataLoader over audited episodes
|
|-- tests/                  pytest suite for loading, triage, CLI, and filtering
|-- examples/
|   |-- README.md           Commands that generated the committed reports
|   |-- pusht_audit.md      Real lerobot/pusht audit report
|   |-- pusht_audit.csv
|   |-- synthetic_audit.md  Synthetic audit report
|   `-- synthetic_audit.csv
|
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- requirements-optional.txt
|-- requirements-dev.txt
`-- .gitignore
```

Generated reports are written to `reports/` and excluded from version control. The committed files in `examples/` are the dry-run outputs named above.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

`pip install -r requirements-dev.txt && pytest` runs the core test suite cleanly, skipping PyTorch tests if `torch` is not installed. Installing `requirements-optional.txt` runs all 30 tests, including the PyTorch dataset tests:

```bash
pip install -r requirements-optional.txt
pytest
```

The suite covers complete-episode limits, loud load failures, explicit synthetic mode, local parquet/CSV loading, stuck-action calibration, timestamp gaps, missing fields, pass-only PyTorch filtering, and CLI exit codes.

## What this does not claim

- It does not train or evaluate a policy.
- It does not reproduce an internal production data pipeline.
- Public `lerobot/pusht` data is a representative episode table. Task content is a 2D push benchmark.
- Synthetic episodes are for offline verification only.
- Thresholds are starting points. Calibrate them to the task SOP before using the report as a training gate.
