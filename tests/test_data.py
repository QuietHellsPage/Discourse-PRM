from pathlib import Path

import pytest

from discourse_prm.data_loader.loader import load_raw_dataset, split_dataset
from discourse_prm.demo import demo_dataset


def test_split_keeps_repeated_problems_together() -> None:
    raw = demo_dataset()
    raw["train"] = raw["train"].select([0, 0, 1])

    splits = split_dataset(raw)
    train_problems = {row["question"]["problem"] for row in splits["train"]}
    validation_problems = {row["question"]["problem"] for row in splits["validation"]}

    assert len(train_problems) == len(validation_problems) == 1
    assert train_problems.isdisjoint(validation_problems)
    assert len(splits["train"]) + len(splits["validation"]) == 3


def test_split_requires_two_distinct_training_problems() -> None:
    raw = demo_dataset()
    raw["train"] = raw["train"].select([0, 0])

    with pytest.raises(ValueError, match="At least two eligible training problems"):
        split_dataset(raw)


def test_load_dataset_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Could not load dataset 'json'"):
        load_raw_dataset(
            "json",
            data_files={"train": str(tmp_path / "missing.jsonl")},
            cache_dir=tmp_path / "cache",
        )
