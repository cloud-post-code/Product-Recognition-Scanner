"""Embed a single listing image with a trained checkpoint: `embed_listing(path) -> ndarray`."""

from __future__ import annotations

import os
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from dinov2_finetune.data import build_eval_transform
from dinov2_finetune.model import Dinov2EmbeddingModel
from dinov2_finetune.track import project_root


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else str(project_root() / path)


def load_model_for_inference(
    checkpoint_path: str,
    config_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> tuple[Dinov2EmbeddingModel, dict, torch.device, dict]:
    ckpt_path = _abs(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if config_path is None:
        cfg = ckpt.get("config", {})
    else:
        with open(_abs(config_path), encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    dev = device or torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model = Dinov2EmbeddingModel(
        model_name=cfg.get("model_name", "facebook/dinov2-small"),
        head_hidden=cfg.get("head_hidden", 512),
        head_out=cfg.get("head_out", 256),
        use_lora=cfg.get("use_lora", False),
        lora_r=cfg.get("lora_r", 8),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        lora_target_modules=cfg.get("lora_target_modules"),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(dev)
    model.eval()
    return model, cfg, dev, ckpt


def embed_listing(
    image: Union[str, Image.Image],
    checkpoint_path: str,
    config_path: Optional[str] = None,
    image_size: Optional[int] = None,
    use_head: Optional[bool] = None,
) -> np.ndarray:
    """
    Return L2-normalized embedding (projection head by default; set use_head=False for CLS only).
    """
    model, cfg, device, ckpt = load_model_for_inference(checkpoint_path, config_path)
    if use_head is None:
        use_head = ckpt.get("use_head", True)
    size = image_size if image_size is not None else int(cfg.get("image_size", 224))

    if isinstance(image, str):
        pil = Image.open(image).convert("RGB")
    else:
        pil = image.convert("RGB")

    tform = build_eval_transform(size)
    x = tform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        z, h = model(x, normalize_head=use_head)
        out = h if use_head else F.normalize(z, dim=-1)
    return out.cpu().numpy().astype(np.float32).squeeze(0)


def embed_batch_paths(
    paths: list[str],
    checkpoint_path: str,
    config_path: Optional[str] = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Embed many image paths; returns (N, D)."""
    model, cfg, device, ckpt = load_model_for_inference(checkpoint_path, config_path)
    use_head = ckpt.get("use_head", True)
    image_size = int(cfg.get("image_size", 224))
    tform = build_eval_transform(image_size)
    outs = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = paths[i : i + batch_size]
            tensors = [tform(Image.open(p).convert("RGB")) for p in batch]
            x = torch.stack(tensors, dim=0).to(device)
            z, h = model(x, normalize_head=use_head)
            o = h if use_head else F.normalize(z, dim=-1)
            outs.append(o.cpu().numpy())
    return np.concatenate(outs, axis=0)
