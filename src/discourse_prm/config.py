"""Configuration for data preparation and PRM experiments."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import torch
from peft import LoraConfig
from transformers import TrainingArguments

DEFAULT_DATASET_ID = "tasksource/PRM800K"
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"
DEFAULT_DATA_FILES = {"train": "phase2_train.jsonl", "test": "phase2_test.jsonl"}
DEFAULT_OUTPUT_DIR = "outputs/baseline"
DEFAULT_SEED = 3407
DEFAULT_VALIDATION_FRACTION = 0.05
DEFAULT_PREPARE_BATCH_SIZE = 64


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    dataset_id: str = DEFAULT_DATASET_ID
    data_files: dict[str, str] = field(default_factory=DEFAULT_DATA_FILES.copy)
    cache_dir: str | Path | None = Path("data/raw")
    max_length: int = 512
    batch_size: int = DEFAULT_PREPARE_BATCH_SIZE
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION
    max_validation_examples: int | None = 1000
    max_train_problems: int | None = None

    def __post_init__(self) -> None:
        """
        Validate the preparation limits.
        """
        if self.max_length < 1 or self.batch_size < 1:
            raise ValueError("max_length and batch_size must be positive")
        if (
            self.max_validation_examples is not None
            and self.max_validation_examples < 1
        ):
            raise ValueError("max_validation_examples must be positive")


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    model_id: str | Path = DEFAULT_MODEL_ID
    dtype: str | torch.dtype = torch.float32
    gradient_checkpointing: bool = True


def default_training_args(**overrides: Any) -> TrainingArguments:
    """
    Build Trainer settings with the baseline experiment defaults.

    Args:
        **overrides: TrainingArguments fields that replace the corresponding defaults.

    Returns:
        Settings for the Transformers Trainer.
    """
    settings: dict[str, Any] = {
        "output_dir": DEFAULT_OUTPUT_DIR,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "learning_rate": 1e-4,
        "max_steps": 10_000,
        "logging_steps": 25,
        "logging_first_step": True,
        "eval_strategy": "steps",
        "eval_steps": 250,
        "save_strategy": "steps",
        "save_steps": 250,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1_macro",
        "greater_is_better": True,
        "dataloader_pin_memory": False,
        "report_to": "tensorboard",
        "seed": DEFAULT_SEED,
        "warmup_steps": 300,
    }
    settings.update(overrides)
    return TrainingArguments(**settings)


def default_lora_config(**overrides: Any) -> LoraConfig:
    """
    Build LoRA settings with the baseline experiment defaults.

    Args:
        **overrides: LoraConfig fields that replace the corresponding defaults.

    Returns:
        Configuration for the PEFT LoRA adapter.
    """
    settings: dict[str, Any] = {
        "r": 8,
        "lora_alpha": 16,
        "target_modules": "all-linear",
    }
    settings.update(overrides)
    return LoraConfig(**settings)


@dataclass(frozen=True, kw_only=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training_args: TrainingArguments = field(default_factory=default_training_args)
    lora_config: LoraConfig = field(default_factory=default_lora_config)

    @property
    def output_dir(self) -> Path:
        """
        Return the directory for checkpoints, models, and metrics.

        Returns:
            The Trainer output path, falling back to the baseline directory.
        """
        return Path(self.training_args.output_dir or DEFAULT_OUTPUT_DIR)

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        """
        Read experiment settings from the model, data, training, and lora tables.

        Args:
            path: Path to the TOML configuration file.

        Returns:
            The experiment configuration with defaults for omitted settings.
        """
        with Path(path).open("rb") as file:
            settings = tomllib.load(file)
        unknown = settings.keys() - {"model", "data", "training", "lora"}
        if unknown:
            raise ValueError(f"Unknown config tables: {', '.join(sorted(unknown))}")
        return cls(
            model=ModelConfig(**settings.get("model", {})),
            data=DataConfig(**settings.get("data", {})),
            training_args=default_training_args(**settings.get("training", {})),
            lora_config=default_lora_config(**settings.get("lora", {})),
        )
