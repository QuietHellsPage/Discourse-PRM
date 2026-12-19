"""Prepare data, train a PRM, and evaluate saved adapters."""

import json
import logging
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import (
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
    Trainer,
    set_seed,
)
from transformers.integrations import TensorBoardCallback
from transformers.trainer import (
    OPTIMIZER_NAME,
    OPTIMIZER_NAME_BIN,
    SCHEDULER_NAME,
    TRAINER_STATE_NAME,
)
from transformers.trainer_callback import TrainerState
from transformers.trainer_utils import get_last_checkpoint

from discourse_prm.config import ExperimentConfig
from discourse_prm.data_loader.loader import (
    filter_dataset,
    load_raw_dataset,
    split_dataset,
)
from discourse_prm.data_loader.prepare import prepare_dataset
from discourse_prm.metrics import compute_metrics
from discourse_prm.models_loader.loader import (
    load_model,
    obtain_model,
    obtain_tokenizer,
)
from discourse_prm.results import RESULTS_FILENAME, ExperimentResult

logger = logging.getLogger(__name__)


def prepare_data(
    config: ExperimentConfig | None = None,
    *,
    raw_dataset: DatasetDict | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> DatasetDict:
    """
    Filter, split by problem, and tokenize raw PRM800K data.

    Args:
        config: Data, model, and seed settings. Defaults to the baseline.
        raw_dataset: Raw train and test splits. Load the configured data when omitted.
        tokenizer: Tokenizer to use. Load it from the configured model when omitted.

    Returns:
        Tokenized train, validation, and test splits.
    """
    config = config or ExperimentConfig()
    data = config.data
    if raw_dataset is None:
        raw_dataset = load_raw_dataset(
            data.dataset_id, data_files=data.data_files, cache_dir=data.cache_dir
        )
    splits = split_dataset(
        raw_dataset,
        seed=config.training_args.seed,
        validation_fraction=data.validation_fraction,
        max_train_problems=data.max_train_problems,
    )
    if tokenizer is None:
        tokenizer = obtain_tokenizer(config.model.model_id)
    prepared = prepare_dataset(
        splits, tokenizer, data.max_length, batch_size=data.batch_size
    )
    logger.info(
        "Prepared examples per split: %s",
        {name: len(split) for name, split in prepared.items()},
    )
    return prepared


def _require_split(dataset: DatasetDict, name: str) -> Dataset:
    """
    Retrieve a nonempty split by name.

    Args:
        dataset: Prepared dataset with named splits.
        name: Split to retrieve.

    Returns:
        The requested prepared split.
    """
    if name not in dataset or len(dataset[name]) == 0:
        raise ValueError(f"The prepared '{name}' split must contain examples")
    return dataset[name]


def _checkpoint_path(
    config: ExperimentConfig, checkpoint: str | Path | bool
) -> str | None:
    """
    Resolve a checkpoint path for the Trainer.

    Args:
        config: Settings that determine the output directory and training backend.
        checkpoint: Explicit path, True for the latest checkpoint, or False to start fresh.

    Returns:
        The checkpoint path, or None when starting fresh.
    """
    if isinstance(checkpoint, bool):
        if not checkpoint:
            return None
        output_dir = config.output_dir
        latest = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
        if latest is None:
            raise FileNotFoundError(f"No checkpoint found in {output_dir}")
        path = Path(latest)
    else:
        path = Path(checkpoint).expanduser()
    state_path = path / TRAINER_STATE_NAME
    if not state_path.is_file():
        raise FileNotFoundError(f"Checkpoint {path} is missing {TRAINER_STATE_NAME}")
    args = config.training_args
    if not args.deepspeed and not args.fsdp:
        has_optimizer = any(
            (path / name).is_file() for name in (OPTIMIZER_NAME, OPTIMIZER_NAME_BIN)
        )
        if not has_optimizer or not (path / SCHEDULER_NAME).is_file():
            raise FileNotFoundError(
                f"Checkpoint {path} is missing optimizer or scheduler state"
            )
    if args.max_steps > 0:
        step = TrainerState.load_from_json(str(state_path)).global_step
        if args.max_steps <= step:
            raise ValueError(
                f"max_steps must be greater than the checkpoint step ({step})"
            )
    return str(path)


def train(
    resume_from_checkpoint: str | Path | bool = False,
    *,
    config: ExperimentConfig | None = None,
    dataset: DatasetDict | None = None,
) -> ExperimentResult:
    """
    Train and test a PRM, then persist the experiment results.

    Args:
        resume_from_checkpoint: Checkpoint path, True for the latest, or False for a fresh run.
        config: Experiment settings. Defaults to the baseline.
        dataset: Train, validation, and test splits prepared with the model's tokenizer.
            Prepare them from config when omitted.

    Returns:
        Training and test metrics, step count, and log history.
    """
    config = config or ExperimentConfig()
    args = config.training_args
    checkpoint = _checkpoint_path(config, resume_from_checkpoint)
    if checkpoint is not None:
        logger.info("Resuming training from %s", checkpoint)
    set_seed(args.seed)
    tokenizer = obtain_tokenizer(config.model.model_id)
    if dataset is None:
        dataset = prepare_data(config, tokenizer=tokenizer)
    train_data = _require_split(dataset, "train")
    validation = _require_split(dataset, "validation").shuffle(seed=args.seed)
    limit = config.data.max_validation_examples
    if limit is not None and len(validation) > limit:
        validation = validation.select(range(limit))
    test = _require_split(dataset, "test")

    model = obtain_model(
        config.model.model_id,
        config.lora_config,
        dtype=config.model.dtype,
        gradient_checkpointing=config.model.gradient_checkpointing,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=validation,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    training = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(config.output_dir / "best"))
    result = ExperimentResult(
        global_step=training.global_step,
        train_metrics=training.metrics,
        test_metrics=trainer.evaluate(test, metric_key_prefix="test"),
        log_history=trainer.state.log_history,
    )
    if trainer.is_world_process_zero():
        path = config.output_dir / RESULTS_FILENAME
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        logger.info("Saved experiment results to %s", path)
    return result


def evaluate(
    config: ExperimentConfig | None = None,
    *,
    model_path: str | Path | None = None,
    dataset: DatasetDict | None = None,
) -> dict[str, float]:
    """
    Load a saved adapter and tokenizer, then evaluate the test split.

    Args:
        config: Experiment settings. Defaults to the baseline.
        model_path: Adapter and tokenizer directory. Defaults to best/ in the output directory.
        dataset: Test split prepared with the saved model's tokenizer. Load and prepare
            test data when omitted.

    Returns:
        Test metrics with keys prefixed by test_.
    """
    config = config or ExperimentConfig()
    path = Path(model_path) if model_path is not None else config.output_dir / "best"
    if not path.is_dir():
        raise FileNotFoundError(f"PRM adapter directory does not exist: {path}")
    tokenizer = obtain_tokenizer(path)
    data = config.data
    if dataset is None:
        if "test" not in data.data_files:
            raise ValueError("data_files must specify the test split")
        raw = load_raw_dataset(
            data.dataset_id,
            data_files={"test": data.data_files["test"]},
            cache_dir=data.cache_dir,
        )
        dataset = prepare_dataset(
            filter_dataset(raw), tokenizer, data.max_length, batch_size=data.batch_size
        )
    test = _require_split(dataset, "test")
    trainer = Trainer(
        model=load_model(path, dtype=config.model.dtype),
        args=config.training_args,
        eval_dataset=test,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.remove_callback(TensorBoardCallback)
    return trainer.evaluate(test, metric_key_prefix="test")
