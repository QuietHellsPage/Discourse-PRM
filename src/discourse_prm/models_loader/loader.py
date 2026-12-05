"""
Load Qwen backbones, tokenizers and PRM adapters.
"""

from copy import deepcopy
from pathlib import Path
from typing import cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils import CONFIG_NAME, SAFETENSORS_WEIGHTS_NAME, WEIGHTS_NAME
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    Qwen3_5TextConfig,
    Qwen3_5TextModel,
)

from discourse_prm.config import default_lora_config
from discourse_prm.models_loader.prm import PRM


def obtain_tokenizer(model_id: str | Path) -> PreTrainedTokenizerBase:
    """
    Load a tokenizer that pads with its end-of-sequence token.

    Args:
        model_id: Hugging Face model ID or local tokenizer directory.

    Returns:
        The tokenizer configured for right padding.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
    except (OSError, ValueError) as error:
        raise OSError(f"Cannot load the tokenizer from {model_id}: {error}") from error
    if tokenizer.eos_token is None:
        raise ValueError(f"The tokenizer at {model_id} has no end-of-sequence token.")
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _obtain_backbone(
    model_id: str | Path, dtype: str | torch.dtype
) -> Qwen3_5TextModel:
    """
    Load the Qwen text backbone and its configuration.

    Args:
        model_id: Hugging Face model ID or local backbone directory.
        dtype: Data type to use when loading backbone weights.

    Returns:
        The pretrained Qwen text backbone.
    """
    source = str(Path(model_id).resolve()) if Path(model_id).is_dir() else str(model_id)
    try:
        config = AutoConfig.from_pretrained(source).get_text_config()
        if not isinstance(config, Qwen3_5TextConfig):
            raise TypeError(
                f"Expected a Qwen3.5 text configuration, got '{config.model_type}'."
            )
        return Qwen3_5TextModel.from_pretrained(source, config=config, dtype=dtype)
    except (OSError, TypeError, ValueError) as error:
        raise OSError(
            f"Cannot load the Qwen backbone from {model_id}: {error}"
        ) from error


def obtain_model(
    model_id: str | Path,
    lora_config: LoraConfig | None = None,
    *,
    dtype: str | torch.dtype = torch.float32,
    gradient_checkpointing: bool = True,
) -> PeftModel:
    """
    Build a PRM with fresh LoRA weights and a trainable reward head.

    Args:
        model_id: Hugging Face model ID or local backbone directory.
        lora_config: LoRA settings. Defaults to the experiment's LoRA settings.
        dtype: Data type to use when loading backbone weights.
        gradient_checkpointing: Whether to recompute activations during backpropagation.

    Returns:
        The Qwen backbone with a reward head and LoRA adapter.
    """
    if lora_config is None:
        adapter = default_lora_config()
    else:
        adapter = deepcopy(lora_config)
    if adapter.task_type is not None:
        raise ValueError("Set LoRA task_type to None when using the PRM reward head.")
    if adapter.target_modules is None and adapter.target_parameters is None:
        adapter.target_modules = default_lora_config().target_modules
    modules_to_save = list(adapter.modules_to_save or [])
    modules_to_save.append("reward_head")
    adapter.modules_to_save = list(dict.fromkeys(modules_to_save))

    model = PRM(_obtain_backbone(model_id, dtype))
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return cast(PeftModel, get_peft_model(model, adapter))


def load_model(
    model_path: str | Path,
    *,
    model_id: str | Path | None = None,
    dtype: str | torch.dtype = torch.float32,
) -> PeftModel:
    """
    Restore a saved PRM adapter and reward head for evaluation.

    Args:
        model_path: Local directory containing adapter configuration and weights.
        model_id: Optional backbone ID or directory that overrides the saved source.
        dtype: Data type to use when loading backbone weights.

    Returns:
        The PRM with the restored adapter and reward head.
    """
    path = Path(model_path)
    if not (path / CONFIG_NAME).is_file() or not any(
        (path / name).is_file() for name in (SAFETENSORS_WEIGHTS_NAME, WEIGHTS_NAME)
    ):
        raise FileNotFoundError(f"No complete PRM adapter found in {path}.")
    try:
        adapter = LoraConfig.from_pretrained(str(path))
    except (OSError, ValueError, TypeError) as error:
        raise OSError(
            f"Cannot read the PRM adapter configuration in {path}: {error}"
        ) from error
    if not isinstance(adapter, LoraConfig) or "reward_head" not in (
        adapter.modules_to_save or []
    ):
        raise ValueError(f"The adapter in {path} must include the LoRA reward head.")

    source = model_id or adapter.base_model_name_or_path
    if not source:
        raise ValueError(f"Specify model_id to restore the backbone for {path}.")
    model = PRM(_obtain_backbone(source, dtype))
    try:
        return PeftModel.from_pretrained(
            model, path, config=adapter, local_files_only=True
        )
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        raise OSError(f"Cannot restore the PRM adapter from {path}: {error}") from error
