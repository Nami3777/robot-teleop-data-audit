from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pytest

from helpers import make_episode_frame, write_parquet
from teleop_data import (
    DataLoadError,
    load_dataset_source,
    load_from_args,
    load_huggingface_dataset,
    load_synthetic_data,
    prepare_frame,
)


def test_max_episodes_keeps_complete_episodes_only():
    frame = make_episode_frame({0: 5, 1: 7, 2: 4})
    limited = prepare_frame(frame, max_episodes=2)
    lengths = limited.groupby("episode_index").size().to_dict()
    assert lengths == {0: 5, 1: 7}
    assert 2 not in set(limited["episode_index"])


def test_row_limit_is_not_applied_by_default():
    frame = make_episode_frame({i: 12 for i in range(6)})
    prepared = prepare_frame(frame)
    assert len(prepared) == 72
    assert prepared.groupby("episode_index").size().min() == 12


def test_synthetic_mode_is_explicit():
    loaded = load_synthetic_data()
    assert loaded.source == "synthetic"
    assert loaded.frame["episode_index"].nunique() == 6
    args = argparse.Namespace(synthetic=True, dataset=None, max_episodes=None)
    from_args = load_from_args(args)
    assert from_args.source == "synthetic"


def test_synthetic_and_dataset_cannot_be_combined():
    args = argparse.Namespace(synthetic=True, dataset="lerobot/pusht", max_episodes=None)
    with pytest.raises(DataLoadError, match="either --synthetic or --dataset"):
        load_from_args(args)


def test_missing_local_path_fails_loudly():
    with pytest.raises(DataLoadError, match="does not exist"):
        load_dataset_source("/tmp/does-not-exist-teleop-audit.parquet")


def test_missing_huggingface_dataset_fails_loudly():
    with pytest.raises(DataLoadError, match="Could not load Hugging Face dataset"):
        load_huggingface_dataset("nami3777/definitely-not-a-real-teleop-dataset")


def test_missing_datasets_package_fails_loudly(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "datasets" or name.startswith("datasets."):
            raise ImportError("No module named datasets")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(DataLoadError, match="datasets"):
        load_huggingface_dataset("lerobot/pusht")


def test_load_local_parquet_file(tmp_path: Path):
    frame = make_episode_frame({0: 6, 1: 8})
    path = write_parquet(frame, tmp_path / "episode_table.parquet")
    loaded = load_dataset_source(str(path))
    assert loaded.source == "local_file"
    assert len(loaded.frame) == 14
    assert loaded.frame.groupby("episode_index").size().to_dict() == {0: 6, 1: 8}


def test_load_local_lerobot_directory_ignores_meta_parquet(tmp_path: Path):
    frame = make_episode_frame({0: 5, 1: 5})
    write_parquet(frame, tmp_path / "data" / "chunk-000" / "file-000.parquet")
    meta = pd.DataFrame({"episode_index": [0, 1], "length": [5, 5]})
    write_parquet(meta, tmp_path / "meta" / "episodes.parquet")
    loaded = load_dataset_source(str(tmp_path))
    assert loaded.source == "local_directory"
    assert list(loaded.frame.columns) == list(frame.columns)
    assert len(loaded.frame) == 10


def test_load_local_csv_with_list_columns(tmp_path: Path):
    frame = make_episode_frame({0: 4})
    csv_path = tmp_path / "episodes.csv"
    serialised = frame.copy()
    serialised["observation.state"] = serialised["observation.state"].map(str)
    serialised["action"] = serialised["action"].map(str)
    serialised.to_csv(csv_path, index=False)
    loaded = load_dataset_source(str(csv_path))
    assert loaded.source == "local_file"
    assert isinstance(loaded.frame.loc[0, "action"], list)
    assert len(loaded.frame.loc[0, "action"]) == 2


def test_empty_directory_fails_loudly(tmp_path: Path):
    with pytest.raises(DataLoadError, match="No .parquet or .csv"):
        load_dataset_source(str(tmp_path))
