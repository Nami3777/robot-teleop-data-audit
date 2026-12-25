Generated with:

```bash
python src/audit_dataset.py --dataset lerobot/pusht --output-prefix pusht_audit
```

# Teleoperation Episode Audit Report

Report prefix: `pusht_audit`
Dataset: `lerobot/pusht`
Source: `huggingface`
Minimum episode length threshold: `10 frames`
Stuck-action delta: `0.001`
Stuck-action consecutive frames: `10`

## Triage Summary

| Status | Count | Action |
|--------|-------|--------|
| pass | 205 | Cleared for training queue |
| review | 1 | Human review recommended before training |
| flag | 0 | Re-collect if possible; exclude from training |

Total episodes inspected: `206`  
Total frames inspected: `25650`  
Median episode length: `122.0 frames`

## Session Pattern

Flag distribution across the collection session by episode order. Clustering in Q3 or Q4 points to session degradation - operator fatigue, equipment wear, or a late interruption - rather than random quality variation.

| session_quartile | episodes | flagged | flag_rate |
| --- | --- | --- | --- |
| Q1 (earliest) | 52 | 0 | 0% |
| Q2 | 51 | 0 | 0% |
| Q3 | 51 | 0 | 0% |
| Q4 (latest) | 52 | 1 | 2% |

## Flagged Episodes

Episodes requiring action before entering the training queue:

| episode_id | frame_count | timestamp_gap_count | longest_stuck_action_run | missing_value_count | status | flags |
| --- | --- | --- | --- | --- | --- | --- |
| 174 | 246 | 0 | 4 | 0 | review | long_episode |

## Flag Reference

- **short_episode**: Possible aborted attempt or incomplete task. Verify against minimum task SOP before including in training.
- **long_episode**: Unusual execution time. Check for operator uncertainty, task interruption, or inconsistent segmentation.
- **repeated_or_stuck_action**: Near-stationary action sequence longer than a brief operator hold. These segments add low-information frames that a policy can overfit on.
- **timestamp_gap**: Logging interruption or sensor handoff gap detected. Data integrity in this window is uncertain; prefer re-collection.
- **missing_values**: One or more required fields are missing or non-finite in this episode. Do not train on incomplete observation or action rows.

## Missing Values

Fields with missing data across the full dataset:

_No missing values detected._

## Detected Schema

- Episode column: `episode_index`
- Timestamp column: `timestamp`
- Action column: `action`

## Loader Notes

- Loaded Hugging Face dataset 'lerobot/pusht'.
- Split: train.
- Rows loaded: 25650; episodes: 206.

## Threshold Reference

- **Minimum episode length**: `10 frames` - set via `--min-episode-frames`
- **Long episode threshold**: `244 frames` - computed as 2x median episode length
- **Timestamp gap**: flags inter-frame gaps larger than 3x the median gap for that episode
- **Stuck action run**: flags sequences of 10+ frames with action delta <= 0.001
