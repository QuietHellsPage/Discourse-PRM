"""Run the training pipeline on a tiny local model and synthetic data."""

from pathlib import Path

from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3_5TextConfig,
    Qwen3_5TextModel,
    set_seed,
)

from discourse_prm.config import (
    DEFAULT_SEED,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    default_training_args,
)
from discourse_prm.labels import Rating
from discourse_prm.results import ExperimentResult
from discourse_prm.train import prepare_data, train

MAX_LENGTH = 64


def _save_demo_model(path: Path) -> None:
    """
    Create and save a reproducibly initialized Qwen model and tokenizer.

    Args:
        path: Directory for the local model and tokenizer files.
    """
    vocabulary = (
        "[UNK] [EOS] Problem Solution : What is 0 1 2 3 4 + ? . "
        "The answer Add the numbers"
    )
    vocab = {token: index for index, token in enumerate(vocabulary.split())}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[EOS]",
    )
    config = Qwen3_5TextConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["full_attention"],
        max_position_embeddings=MAX_LENGTH,
        pad_token_id=fast_tokenizer.pad_token_id,
        eos_token_id=fast_tokenizer.eos_token_id,
    )
    set_seed(DEFAULT_SEED)
    Qwen3_5TextModel(config).save_pretrained(path)
    fast_tokenizer.save_pretrained(path)


def _demo_split(*problems: tuple[int, int]) -> Dataset:
    """
    Turn addition problems into PRM800K-style rows.

    Args:
        *problems: Pairs of integers to add.

    Returns:
        A dataset with rated completions for each problem.
    """
    return Dataset.from_list(
        [
            {
                "question": {"problem": f"What is {left} + {right}?"},
                "label": {
                    "finish_reason": "solution",
                    "steps": [
                        {
                            "completions": [
                                {"text": text, "rating": rating.value, "flagged": False}
                                for rating, text in (
                                    (Rating.INCORRECT, "The answer is 0."),
                                    (Rating.NEUTRAL, "Add the numbers."),
                                    (Rating.CORRECT, f"The answer is {left + right}."),
                                )
                            ],
                            "chosen_completion": 2,
                            "human_completion": None,
                        }
                    ],
                },
                "is_quality_control_question": False,
                "is_initial_screening_question": False,
            }
            for left, right in problems
        ]
    )


def demo_dataset() -> DatasetDict:
    """
    Create synthetic data for the offline demo.

    Returns:
        Raw training and test splits in PRM800K format.
    """
    return DatasetDict(train=_demo_split((1, 1), (2, 1)), test=_demo_split((2, 2)))


def run_demo(
    output_dir: Path,
    *,
    max_steps: int = 1,
    resume_from_checkpoint: str | Path | bool = False,
) -> ExperimentResult:
    """
    Train and evaluate a tiny local PRM on CPU.

    Args:
        output_dir: Directory for the base model and experiment artifacts.
        max_steps: Total number of training steps, including resumed steps.
        resume_from_checkpoint: Checkpoint path or True to use the latest checkpoint.

    Returns:
        Training and test metrics, step count, and log history.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    model_path = output_dir.resolve() / "demo-base"
    _save_demo_model(model_path)
    config = ExperimentConfig(
        data=DataConfig(max_length=MAX_LENGTH),
        model=ModelConfig(model_id=model_path, gradient_checkpointing=False),
        training_args=default_training_args(
            output_dir=str(output_dir),
            use_cpu=True,
            max_steps=max_steps,
            gradient_accumulation_steps=1,
            lr_scheduler_type="constant",
            logging_steps=1,
            eval_steps=1,
            save_steps=1,
            warmup_steps=0,
            disable_tqdm=True,
        ),
    )
    data = prepare_data(config, raw_dataset=demo_dataset())
    return train(resume_from_checkpoint, config=config, dataset=data)
