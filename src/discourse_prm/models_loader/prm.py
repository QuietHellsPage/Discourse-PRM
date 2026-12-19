"""
Classify PRM steps using the final non-padding state of a Qwen backbone.
"""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5TextModel

from discourse_prm.labels import LABEL_IDS


class PRM(nn.Module):
    """
    Add a reward head that classifies reasoning steps.
    """

    base_model_prefix = "backbone"

    def __init__(self, backbone: Qwen3_5TextModel) -> None:
        """
        Initialize the reward head for the backbone's hidden size.

        Args:
            backbone: Pretrained Qwen text model that encodes reasoning steps.
        """
        super().__init__()
        self.config = backbone.config
        self.config.num_labels = len(LABEL_IDS)
        self.name_or_path = backbone.name_or_path
        self.backbone = backbone
        self.reward_head = nn.Linear(backbone.config.hidden_size, len(LABEL_IDS))

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict[str, object] | None = None,
        every_n_layers: int = 1,
        offload: bool = False,
    ) -> None:
        """
        Enable activation checkpointing on the backbone.

        Args:
            gradient_checkpointing_kwargs: Options passed to PyTorch checkpointing.
            every_n_layers: Interval between checkpointed decoder layers.
            offload: Whether to store checkpointed activations on the CPU.
        """
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
            every_n_layers=every_n_layers,
            offload=offload,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """
        Classify steps using their final unpadded token.

        Args:
            input_ids: Right-padded token IDs with shape (batch, sequence).
            attention_mask: Mask with one for each token and zero for padding.
            labels: Optional class ID for each example.

        Returns:
            A dictionary with class logits and cross-entropy loss.
            The loss is None when labels are omitted.
        """
        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        positions = attention_mask.sum(dim=1) - 1
        batch = torch.arange(input_ids.shape[0], device=input_ids.device)
        logits = self.reward_head(
            hidden[batch, positions].to(dtype=self.reward_head.weight.dtype)
        )
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}
