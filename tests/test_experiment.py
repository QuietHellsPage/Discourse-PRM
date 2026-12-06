from pathlib import Path

import pytest
from transformers import LlamaConfig

from discourse_prm.config import ExperimentConfig, default_training_args
from discourse_prm.demo import run_demo
from discourse_prm.models_loader.loader import obtain_model
from discourse_prm.results import load_results
from discourse_prm.train import train


def test_demo_trains_and_saves_results(tmp_path: Path) -> None:
    result = run_demo(tmp_path)

    assert result["global_step"] == 1
    assert "test_accuracy" in result["test_metrics"]
    assert load_results(tmp_path) == result


def test_model_rejects_incompatible_backbone(tmp_path: Path) -> None:
    LlamaConfig().save_pretrained(tmp_path)

    with pytest.raises(OSError, match="Expected a Qwen3.5 text configuration"):
        obtain_model(tmp_path)


def test_resume_requires_checkpoint(tmp_path: Path) -> None:
    config = ExperimentConfig(
        training_args=default_training_args(output_dir=str(tmp_path), use_cpu=True)
    )

    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        train(resume_from_checkpoint=True, config=config)
