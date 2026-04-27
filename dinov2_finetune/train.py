"""Train / eval entrypoint: `python -m dinov2_finetune.train --config configs/stage1_probe.yaml`"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from dinov2_finetune.data import (
    HardNegativePairDataset,
    PairContrastiveDataset,
    build_train_transform,
    load_etsy_pairs,
    make_keyword_weighted_sampler,
    split_by_listing_id,
)
from dinov2_finetune.evaluate import per_keyword_metrics, run_eval_bundle
from dinov2_finetune.loss import ntxent_loss, supcon_hard_negatives_loss
from dinov2_finetune.mining import build_hard_negative_index, embed_all_image1
from dinov2_finetune.model import (
    Dinov2EmbeddingModel,
    count_trainable_params,
    freeze_backbone_non_lora,
    freeze_entire_backbone,
    unfreeze_head,
    unfreeze_last_n_blocks,
)
from dinov2_finetune.track import (
    RunLogger,
    append_epoch_progress_md,
    append_experiments_md,
    make_run_dir,
    project_root,
)


def resolve_path(p: str) -> str:
    if os.path.isabs(p):
        return p
    return str(project_root() / p)


def resolve_dataset_paths(dataset_path: Any) -> Any:
    if isinstance(dataset_path, list):
        return [resolve_path(str(p)) for p in dataset_path]
    if isinstance(dataset_path, str) and ("," in dataset_path or ";" in dataset_path):
        parts = [x.strip() for x in dataset_path.replace(";", ",").split(",") if x.strip()]
        return [resolve_path(p) for p in parts]
    if isinstance(dataset_path, str):
        return resolve_path(dataset_path)
    return dataset_path


def get_device(cfg: dict) -> torch.device:
    if cfg.get("device"):
        return torch.device(cfg["device"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg: dict) -> Dinov2EmbeddingModel:
    return Dinov2EmbeddingModel(
        model_name=cfg.get("model_name", "facebook/dinov2-small"),
        head_hidden=cfg.get("head_hidden", 512),
        head_out=cfg.get("head_out", 256),
        use_lora=cfg.get("use_lora", False),
        lora_r=cfg.get("lora_r", 8),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        lora_target_modules=cfg.get("lora_target_modules"),
    )


def apply_training_mode(model: Dinov2EmbeddingModel, cfg: dict) -> None:
    """Freeze/unfreeze per stage."""
    if cfg.get("use_lora"):
        freeze_backbone_non_lora(model)
        from dinov2_finetune.model import enable_lora_trainable

        enable_lora_trainable(model)
    else:
        freeze_entire_backbone(model)
        n_unfreeze = int(cfg.get("unfreeze_last_n_blocks", 0))
        if n_unfreeze > 0 and not cfg.get("freeze_backbone", True):
            unfreeze_last_n_blocks(model, n_unfreeze)
        elif cfg.get("freeze_backbone", True):
            freeze_entire_backbone(model)

    unfreeze_head(model)


def optimizer_for_model(model: Dinov2EmbeddingModel, cfg: dict) -> torch.optim.Optimizer:
    lr_head = cfg.get("learning_rate", cfg.get("learning_rate_head", 1e-3))
    lr_back = cfg.get("learning_rate_backbone", lr_head * 0.1)
    wd = cfg.get("weight_decay", 0.05)

    head_params = list(model.head.parameters())
    back_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]

    if back_params and cfg.get("unfreeze_last_n_blocks", 0) > 0 and not cfg.get("use_lora"):
        return AdamW(
            [
                {"params": back_params, "lr": lr_back},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=wd,
        )
    if cfg.get("use_lora"):
        lora_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
        return AdamW(
            [
                {"params": lora_params, "lr": cfg.get("learning_rate", 2e-4)},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=wd,
        )
    return AdamW(head_params, lr=lr_head, weight_decay=wd)


def lr_scheduler(optimizer, cfg: dict, steps_per_epoch: int, total_epochs: int):
    import math

    warmup_epochs = float(cfg.get("warmup_epochs", 1))
    warmup_steps = int(warmup_epochs * steps_per_epoch)
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_checkpoint_into_model(model: nn.Module, path: Optional[str], strict: bool = False) -> None:
    if not path:
        return
    path = resolve_path(path)
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=strict)


def train_one_epoch_ntxent(
    model: Dinov2EmbeddingModel,
    loader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    temperature: float,
    scaler: Optional[torch.cuda.amp.GradScaler],
    max_steps: Optional[int] = None,
) -> float:
    model.train()
    total = 0.0
    n = 0
    use_amp = scaler is not None and device.type == "cuda"
    for batch in loader:
        if max_steps is not None and n >= max_steps:
            break
        a = batch["anchor"].to(device)
        p = batch["positive"].to(device)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.cuda.amp.autocast():
                _, za = model(a, normalize_head=True)
                _, zp = model(p, normalize_head=True)
                loss = ntxent_loss(za, zp, temperature)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            _, za = model(a, normalize_head=True)
            _, zp = model(p, normalize_head=True)
            loss = ntxent_loss(za, zp, temperature)
            loss.backward()
            optimizer.step()
        if scheduler:
            scheduler.step()
        total += float(loss.detach().cpu())
        n += 1
    return total / max(1, n)


def train_one_epoch_hard(
    model: Dinov2EmbeddingModel,
    loader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    temperature: float,
    scaler: Optional[torch.cuda.amp.GradScaler],
    max_steps: Optional[int] = None,
) -> float:
    model.train()
    total = 0.0
    n = 0
    use_amp = scaler is not None and device.type == "cuda"
    for batch in tqdm(loader, desc="Stage4 train", leave=False):
        if max_steps is not None and n >= max_steps:
            break
        a = batch["anchor"].to(device)
        p = batch["positive"].to(device)
        negs = batch["negatives"].to(device)
        bsz, k, c, h, w = negs.shape
        flat = negs.reshape(bsz * k, c, h, w)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.cuda.amp.autocast():
                _, za = model(a, normalize_head=True)
                _, zp = model(p, normalize_head=True)
                _, z_flat = model(flat, normalize_head=True)
                zn = z_flat.reshape(bsz, k, -1)
                loss = supcon_hard_negatives_loss(za, zp, zn, temperature)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            _, za = model(a, normalize_head=True)
            _, zp = model(p, normalize_head=True)
            _, z_flat = model(flat, normalize_head=True)
            zn = z_flat.reshape(bsz, k, -1)
            loss = supcon_hard_negatives_loss(za, zp, zn, temperature)
            loss.backward()
            optimizer.step()
        if scheduler:
            scheduler.step()
        total += float(loss.detach().cpu())
        n += 1
    return total / max(1, n)


def run_stage0(cfg: dict, run_dir: Path, dataset_dir: str) -> dict[str, float]:
    device = get_device(cfg)
    model = build_model(cfg)
    model.to(device)
    freeze_entire_backbone(model)
    unfreeze_head(model)
    # Baseline: backbone CLS only (ignore random head)
    root = str(project_root())
    ds = load_etsy_pairs(cfg["dataset_path"], root)
    splits = split_by_listing_id(
        ds,
        cfg.get("train_ratio", 0.8),
        cfg.get("val_ratio", 0.1),
        cfg.get("test_ratio", 0.1),
        cfg.get("split_seed", 42),
    )
    test_ds = splits["test"]
    confusion = run_dir / "confusion_stage0_test.png"
    metrics = run_eval_bundle(
        model,
        test_ds,
        device,
        batch_size=cfg.get("eval_batch_size", 64),
        use_head=False,
        num_workers=0,
        confusion_path=str(confusion),
    )
    logger = RunLogger(run_dir, cfg.get("hypothesis", ""), cfg, dataset_dir=dataset_dir)
    logger.log_event(event="stage0_only", test_metrics=metrics)
    append_experiments_md(
        title=f"Stage 0 baseline ({run_dir.name})",
        hypothesis=cfg.get("hypothesis", ""),
        config_summary=f"frozen DINOv2 CLS, eval only, dataset_path={cfg['dataset_path']}",
        result_table="\n".join(f"| {k} | {v:.4f} |" for k, v in metrics.items()),
        conclusion="Frozen backbone embeddings without projection head (L2-normalized CLS).",
        next_step="Run Stage 1 projection-head sweep.",
    )
    return metrics


def run_train(cfg: dict, run_dir: Path, dataset_dir: str) -> dict[str, Any]:
    device = get_device(cfg)
    stage = cfg.get("stage", "train")

    root = str(project_root())
    ds = load_etsy_pairs(cfg["dataset_path"], root)
    splits = split_by_listing_id(
        ds,
        cfg.get("train_ratio", 0.8),
        cfg.get("val_ratio", 0.1),
        cfg.get("test_ratio", 0.1),
        cfg.get("split_seed", 42),
    )
    train_ds = splits["train"]
    val_ds = splits["validation"]
    test_ds = splits["test"]

    if cfg.get("filter_keywords"):
        keep = {str(x) for x in cfg.get("filter_keywords", []) if str(x).strip()}
        if keep and "keyword_seed" in train_ds.column_names:
            idx = [i for i, kw in enumerate(train_ds["keyword_seed"]) if str(kw) in keep]
            train_ds = train_ds.select(idx)

    eval_datasets: dict[str, Any] = {}
    for spec in cfg.get("extra_eval_datasets", []):
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name", "")).strip()
        path = spec.get("path")
        if not name or not path:
            continue
        eval_datasets[name] = load_etsy_pairs(path, root)

    image_size = int(cfg.get("image_size", 224))
    train_t = build_train_transform(image_size)

    model = build_model(cfg)
    load_checkpoint_into_model(model, cfg.get("init_checkpoint"), strict=False)
    apply_training_mode(model, cfg)
    model.to(device)

    logger = RunLogger(run_dir, cfg.get("hypothesis", ""), cfg, dataset_dir=dataset_dir)

    use_hardneg = bool(cfg.get("use_hard_negatives", False)) or stage in {"stage4", "stage5", "stage5b"}
    if use_hardneg:
        mine_ckpt = cfg.get("mine_checkpoint") or cfg.get("init_checkpoint")
        load_checkpoint_into_model(model, mine_ckpt, strict=False)
        model.eval()
        use_head_mine = not cfg.get("mine_with_backbone_only", False)
        print(
            f"[stage4] Mining embeddings for {len(train_ds)} train rows (this runs once per run)…",
            flush=True,
        )
        emb = embed_all_image1(
            model,
            train_ds,
            device,
            batch_size=cfg.get("eval_batch_size", 64),
            use_head=use_head_mine,
        )
        if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        lids = np.asarray(train_ds["listing_id"], dtype=np.int64)
        keyword_ids = None
        if cfg.get("same_keyword_mining") and "keyword_seed" in train_ds.column_names:
            kws = [str(x) for x in train_ds["keyword_seed"]]
            vocab = {k: i for i, k in enumerate(sorted(set(kws)))}
            keyword_ids = np.asarray([vocab[k] for k in kws], dtype=np.int64)
        hard = build_hard_negative_index(
            emb,
            lids,
            k=int(cfg.get("hard_negatives_k", 4)),
            same_keyword=bool(cfg.get("same_keyword_mining", False)),
            keyword_ids=keyword_ids,
        )
        del emb
        tr_set = HardNegativePairDataset(train_ds, train_t, hard, k=int(cfg.get("hard_negatives_k", 4)))
        sampler = None
        if cfg.get("category_weighting"):
            sampler = make_keyword_weighted_sampler(
                train_ds,
                cfg.get("weak_keywords", []),
                float(cfg.get("weak_keyword_weight", 3.0)),
            )
        train_loader = DataLoader(
            tr_set,
            batch_size=cfg.get("batch_size", 32),
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=int(cfg.get("num_workers", 0)),
            drop_last=True,
        )
        train_fn = train_one_epoch_hard
        print(
            f"[stage4] Training with hard negatives: {len(train_loader)} steps/epoch, "
            f"batch_size={cfg.get('batch_size', 32)} (slower per step than stage 3 due to extra negatives).",
            flush=True,
        )
    else:
        tr_set = PairContrastiveDataset(train_ds, train_t)
        sampler = None
        if cfg.get("category_weighting"):
            sampler = make_keyword_weighted_sampler(
                train_ds,
                cfg.get("weak_keywords", []),
                float(cfg.get("weak_keyword_weight", 3.0)),
            )
        train_loader = DataLoader(
            tr_set,
            batch_size=cfg.get("batch_size", 64),
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=int(cfg.get("num_workers", 0)),
            drop_last=True,
        )
        train_fn = train_one_epoch_ntxent

    val_loader = None  # metrics from full val embed each epoch
    optimizer = optimizer_for_model(model, cfg)
    epochs = int(cfg.get("epochs", 10))
    steps_per_epoch = len(train_loader)
    scheduler = lr_scheduler(optimizer, cfg, steps_per_epoch, epochs)

    scaler = torch.cuda.amp.GradScaler() if cfg.get("mixed_precision") and device.type == "cuda" else None
    temperature = float(cfg.get("temperature", 0.07))
    patience = int(cfg.get("early_stop_patience", 3))
    best_r1 = -1.0
    bad = 0
    best_state: Optional[dict] = None

    for epoch in range(epochs):
        t0 = time.time()
        loss = train_fn(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            temperature,
            scaler,
            max_steps=cfg.get("max_steps_per_epoch"),
        )
        val_metrics = run_eval_bundle(
            model,
            val_ds,
            device,
            batch_size=cfg.get("eval_batch_size", 64),
            use_head=True,
            num_workers=0,
        )
        wall = time.time() - t0
        logger.log_epoch(epoch, loss, val_metrics, wall_s=wall)
        for name, extra_ds in eval_datasets.items():
            extra_metrics, e1, e2, lids = run_eval_bundle(
                model,
                extra_ds,
                device,
                batch_size=cfg.get("eval_batch_size", 64),
                use_head=True,
                num_workers=0,
                return_embeddings=True,
            )
            row = {"metrics": extra_metrics}
            if cfg.get("extra_eval_per_keyword", True):
                row["per_keyword"] = per_keyword_metrics(extra_ds, e1, e2, lids)
            logger.log_event(event="extra_eval", epoch=epoch, dataset=name, **row)
        if stage == "stage2":
            append_epoch_progress_md(run_dir, epoch, loss, val_metrics, wall_s=wall)
        r1 = val_metrics.get("R@1", 0.0)
        if r1 > best_r1 + 1e-6:
            best_r1 = r1
            bad = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = run_dir / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "use_head": True,
        },
        ckpt_path,
    )

    confusion = run_dir / f"confusion_{stage}_test.png"
    test_metrics = run_eval_bundle(
        model,
        test_ds,
        device,
        batch_size=cfg.get("eval_batch_size", 64),
        use_head=True,
        num_workers=0,
        confusion_path=str(confusion),
    )
    logger.log_final(test_metrics, str(ckpt_path))

    tbl = "\n".join(f"| {k} | {v:.4f} |" for k, v in test_metrics.items())
    append_experiments_md(
        title=f"{stage} ({run_dir.name})",
        hypothesis=cfg.get("hypothesis", ""),
        config_summary=str({k: cfg[k] for k in ("learning_rate", "batch_size", "epochs", "temperature") if k in cfg}),
        result_table=tbl,
        conclusion=f"Trainable params: {count_trainable_params(model)}. Best val R@1 ≈ {best_r1:.4f}.",
        next_step="Proceed to next stage if val R@1 improved vs previous stage.",
    )

    return {"test_metrics": test_metrics, "checkpoint": str(ckpt_path), "best_val_r1": best_r1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="key=val overrides e.g. learning_rate=1e-3 batch_size=64",
    )
    args = parser.parse_args()

    cfg_path = args.config
    if not os.path.isabs(cfg_path):
        cfg_path = str(project_root() / cfg_path)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["dataset_path"] = resolve_dataset_paths(cfg["dataset_path"])
    for spec in cfg.get("extra_eval_datasets", []):
        if isinstance(spec, dict) and spec.get("path"):
            spec["path"] = resolve_dataset_paths(spec["path"])

    for o in args.override:
        if "=" not in o:
            continue
        k, v = o.split("=", 1)
        k = k.strip()
        v = v.strip()
        if v.lower() in ("true", "false"):
            cfg[k] = v.lower() == "true"
        else:
            try:
                if "." in v or "e" in v.lower():
                    cfg[k] = float(v)
                else:
                    cfg[k] = int(v)
            except ValueError:
                cfg[k] = v

    if isinstance(cfg["dataset_path"], list):
        dataset_dir = ""
    else:
        dataset_dir = str(cfg["dataset_path"])
    run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(cfg.get("stage", "run"))
    run_dir.mkdir(parents=True, exist_ok=True)

    stage = cfg.get("stage", "")
    if stage == "stage0":
        run_stage0(cfg, run_dir, dataset_dir)
    else:
        run_train(cfg, run_dir, dataset_dir)


if __name__ == "__main__":
    main()
