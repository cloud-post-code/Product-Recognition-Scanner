"""DINOv2 ViT backbone + projection head; freeze schedule; optional LoRA."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Dinov2EmbeddingModel(nn.Module):
    """DINOv2 backbone + optional L2-normalized projection head."""

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        head_hidden: int = 512,
        head_out: int = 256,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden = int(self.backbone.config.hidden_size)
        self.head = ProjectionHead(hidden, head_hidden, head_out)
        self._hidden = hidden
        self._use_lora_applied = False

        if use_lora:
            if lora_target_modules is None:
                lora_target_modules = ["query", "key", "value"]
            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, cfg)
            self._use_lora_applied = True

    @property
    def hidden_size(self) -> int:
        return self._hidden

    def encode_backbone(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values)
        # last_hidden_state: [B, 1+patch, C]; CLS at 0
        return out.last_hidden_state[:, 0]

    def forward(
        self,
        pixel_values: torch.Tensor,
        normalize_head: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_backbone(pixel_values)
        h = self.head(z)
        if normalize_head:
            h = F.normalize(h, dim=-1)
        return z, h


def _vit_inner(model: Dinov2EmbeddingModel):
    enc = model.backbone
    if hasattr(enc, "base_model") and hasattr(enc.base_model, "model"):
        return enc.base_model.model
    return enc


def freeze_backbone_non_lora(model: Dinov2EmbeddingModel) -> None:
    """Set all backbone base weights to not train; leave LoRA adapter params unchanged."""
    for name, p in model.backbone.named_parameters():
        if "lora" in name.lower():
            continue
        p.requires_grad = False


def freeze_entire_backbone(model: Dinov2EmbeddingModel) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = False


def enable_lora_trainable(model: Dinov2EmbeddingModel) -> None:
    for name, p in model.backbone.named_parameters():
        if "lora" in name.lower():
            p.requires_grad = True


def unfreeze_last_n_blocks(model: Dinov2EmbeddingModel, n: int) -> None:
    """Unfreeze last n encoder blocks + layernorm; freeze the rest (including LoRA unless in blocks)."""
    freeze_entire_backbone(model)
    if n <= 0:
        return
    inner = _vit_inner(model)
    layers = inner.encoder.layer
    total = len(layers)
    for i in range(max(0, total - n), total):
        for p in layers[i].parameters():
            p.requires_grad = True
    if hasattr(inner, "layernorm"):
        for p in inner.layernorm.parameters():
            p.requires_grad = True


def unfreeze_head(model: Dinov2EmbeddingModel) -> None:
    for p in model.head.parameters():
        p.requires_grad = True


def freeze_head(model: Dinov2EmbeddingModel) -> None:
    for p in model.head.parameters():
        p.requires_grad = False


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
