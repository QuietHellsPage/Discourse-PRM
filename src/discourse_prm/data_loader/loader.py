from pathlib import Path
from random import Random

from datasets import DatasetDict, load_dataset
from datasets.exceptions import DatasetsError

from discourse_prm.config import (
    DEFAULT_DATA_FILES,
    DEFAULT_SEED,
    DEFAULT_VALIDATION_FRACTION,
)


def load_raw_dataset(
    dataset_id: str,
    *,
    data_files: dict[str, str] | None = None,
    cache_dir: str | Path | None = None,
) -> DatasetDict:
    """
    Load raw PRM800K-format splits from the Hub or local files.

    Args:
        dataset_id: Hugging Face dataset identifier or a local loader such as "json".
        data_files: Files by split name. Defaults to the PRM800K phase 2 files.
        cache_dir: Cache directory. None uses the Hugging Face default.

    Returns:
        Raw dataset splits as loaded from the source.
    """
    try:
        return load_dataset(
            dataset_id,
            data_files=DEFAULT_DATA_FILES.copy() if data_files is None else data_files,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
    except (DatasetsError, OSError, ValueError) as error:
        raise RuntimeError(f"Could not load dataset '{dataset_id}': {error}") from error


def filter_dataset(dataset: DatasetDict) -> DatasetDict:
    """
    Keep regular questions whose labels end in a solution or an error.

    Args:
        dataset: Raw PRM800K-format dataset splits.

    Returns:
        Dataset splits containing the eligible rows.
    """
    try:
        return dataset.filter(
            lambda row: (
                not row["is_quality_control_question"]
                and not row["is_initial_screening_question"]
                and row["label"]["finish_reason"] in ("solution", "found_error")
            )
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid PRM800K row: {error}") from error


def split_dataset(
    dataset: DatasetDict,
    *,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    max_train_problems: int | None = None,
) -> DatasetDict:
    """
    Filter raw splits and hold out validation problems from raw training data.

    Args:
        dataset: Raw dataset containing train and test splits.
        seed: Seed used to shuffle unique training problems before splitting.
        validation_fraction: Fraction of unique problems to hold out, between 0 and 1.
        max_train_problems: Maximum number of training problems. None keeps all.

    Returns:
        Filtered train, validation, and test splits. Train and validation contain
        disjoint problems, with at least one held out for validation.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if max_train_problems is not None and max_train_problems < 1:
        raise ValueError("max_train_problems must be positive.")
    if not {"train", "test"}.issubset(dataset):
        raise ValueError("The raw dataset must contain train and test splits.")

    dataset = filter_dataset(DatasetDict(train=dataset["train"], test=dataset["test"]))
    train = dataset["train"]
    try:
        problems = sorted(
            {row["question"]["problem"] for row in train.select_columns("question")}
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid PRM800K training question: {error}") from error
    if len(problems) < 2:
        raise ValueError(
            "At least two eligible training problems are needed to create train and validation splits."
        )
    if not dataset["test"]:
        raise ValueError("The test split is empty after filtering.")

    Random(seed).shuffle(problems)
    validation_count = max(1, int(len(problems) * validation_fraction))
    validation_problems = set(problems[:validation_count])
    training_problems = problems[validation_count:]
    if max_train_problems is not None:
        training_problems = training_problems[:max_train_problems]
    training_problem_set = set(training_problems)

    return DatasetDict(
        train=train.filter(
            lambda row: row["question"]["problem"] in training_problem_set
        ),
        validation=train.filter(
            lambda row: row["question"]["problem"] in validation_problems
        ),
        test=dataset["test"],
    )


def obtain_dataset(
    dataset_id: str,
    *,
    data_files: dict[str, str] | None = None,
    cache_dir: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    max_train_problems: int | None = None,
) -> DatasetDict:
    """
    Load and filter raw data, then split training examples by problem.

    Args:
        dataset_id: Hugging Face dataset identifier or a local loader such as "json".
        data_files: Files by split name. Defaults to the PRM800K phase 2 files.
        cache_dir: Cache directory. None uses the Hugging Face default.
        seed: Seed used to shuffle unique training problems before splitting.
        validation_fraction: Fraction of unique problems to hold out, between 0 and 1.
        max_train_problems: Maximum number of training problems. None keeps all.

    Returns:
        Filtered train, validation, and test splits.
    """
    dataset = load_raw_dataset(dataset_id, data_files=data_files, cache_dir=cache_dir)
    return split_dataset(
        dataset,
        seed=seed,
        validation_fraction=validation_fraction,
        max_train_problems=max_train_problems,
    )
