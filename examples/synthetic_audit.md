Generated with:

```bash
python src/audit_dataset.py --synthetic --output-prefix synthetic_audit
```

# Teleoperation Episode Audit Report

Report prefix: `synthetic_audit`
Dataset: `synthetic/teleop_debug`
Source: `synthetic`
Minimum episode length threshold: `10 frames`
Stuck-action delta: `0.001`
Stuck-action consecutive frames: `10`

## Triage Summary

| Status | Count | Action |
|--------|-------|--------|
| pass | 1 | Cleared for training queue |
| review | 1 | Human review recommended before training |
| flag | 4 | Re-collect if possible; exclude from training |

Total episodes inspected: `6`  
Total frames inspected: `130`  
Median episode length: `26.0 frames`

## Session Pattern

Flag distribution across the collection session by episode order. Clustering in Q3 or Q4 points to session degradation - operator fatigue, equipment wear, or a late interruption - rather than random quality variation.

| session_quartile | episodes | flagged | flag_rate |
| --- | --- | --- | --- |
| Q1 (earliest) | 2 | 2 | 100% |
| Q2 | 1 | 1 | 100% |
| Q3 | 1 | 1 | 100% |
| Q4 (latest) | 2 | 1 | 50% |

## Flagged Episodes

Episodes requiring action before entering the training queue:

| episode_id | frame_count | timestamp_gap_count | longest_stuck_action_run | missing_value_count | status | flags |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 8 | 0 | 0 | 0 | flag | short_episode |
| 1 | 24 | 1 | 0 | 0 | flag | timestamp_gap |
| 2 | 36 | 0 | 13 | 0 | review | repeated_or_stuck_action |
| 3 | 4 | 0 | 0 | 0 | flag | short_episode |
| 4 | 28 | 0 | 0 | 2 | flag | missing_values |

## Flag Reference

- **short_episode**: Possible aborted attempt or incomplete task. Verify against minimum task SOP before including in training.
- **long_episode**: Unusual execution time. Check for operator uncertainty, task interruption, or inconsistent segmentation.
- **repeated_or_stuck_action**: Near-stationary action sequence longer than a brief operator hold. These segments add low-information frames that a policy can overfit on.
- **timestamp_gap**: Logging interruption or sensor handoff gap detected. Data integrity in this window is uncertain; prefer re-collection.
- **missing_values**: One or more required fields are missing or non-finite in this episode. Do not train on incomplete observation or action rows.

## Missing Values

Fields with missing data across the full dataset:

| column | missing_count |
| --- | --- |
| action | 2 |

## Detected Schema

- Episode column: `episode_index`
- Timestamp column: `timestamp`
- Action column: `action`

## Loader Notes

- Loaded synthetic episodes with labeled defects for offline verification.
- Synthetic mode is explicit: pass --synthetic. Public datasets are never substituted silently.
- Rows loaded: 130; episodes: 6.

## Threshold Reference

- **Minimum episode length**: `10 frames` - set via `--min-episode-frames`
- **Long episode threshold**: `52 frames` - computed as 2x median episode length
- **Timestamp gap**: flags inter-frame gaps larger than 3x the median gap for that episode
- **Stuck action run**: flags sequences of 10+ frames with action delta <= 0.001
