"""Retrieval R@k, MRR, ROC-AUC, confusion contact sheet; CLI for standalone eval."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from typing import Any, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from dinov2_finetune.data import EvalPairDataset, build_eval_transform, load_etsy_pairs, split_by_listing_id
from dinov2_finetune.model import Dinov2EmbeddingModel


@torch.no_grad()
def embed_loader(
    model: Dinov2EmbeddingModel,
    loader: DataLoader,
    device: torch.device,
    use_head: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns e1, e2, listing_ids as numpy."""
    e1_list = []
    e2_list = []
    lids = []
    for batch in tqdm(loader, desc="Embedding", leave=False):
        x1 = batch["image_1"].to(device)
        x2 = batch["image_2"].to(device)
        z1, h1 = model(x1, normalize_head=use_head)
        z2, h2 = model(x2, normalize_head=use_head)
        out1 = h1 if use_head else F.normalize(z1, dim=-1)
        out2 = h2 if use_head else F.normalize(z2, dim=-1)
        e1_list.append(out1.cpu().numpy())
        e2_list.append(out2.cpu().numpy())
        lids.append(batch["listing_id"].numpy())
    e1 = np.concatenate(e1_list, axis=0)
    e2 = np.concatenate(e2_list, axis=0)
    lid = np.concatenate(lids, axis=0)
    return e1, e2, lid


def retrieval_metrics(e1: np.ndarray, e2: np.ndarray) -> dict[str, float]:
    """One-to-one: query e1[i] matches gallery e2[i]."""
    sim = e1 @ e2.T
    n = sim.shape[0]
    ranks = []
    for i in range(n):
        row = sim[i]
        order = np.argsort(-row)
        pos = int(np.where(order == i)[0][0])
        ranks.append(pos + 1)
    ranks = np.array(ranks, dtype=np.float64)
    out: dict[str, float] = {}
    for k in (1, 5, 10):
        out[f"R@{k}"] = float(np.mean(ranks <= k))
    out["MRR"] = float(np.mean(1.0 / ranks))
    return out


def roc_auc_cosine(
    e1: np.ndarray,
    e2: np.ndarray,
    listing_ids: np.ndarray,
    n_neg_samples: int = 5000,
    seed: int = 42,
) -> float:
    """Binary: positive = cosine between paired e1,e2; negative = random different-listing pairs."""
    rng = np.random.default_rng(seed)
    n = len(listing_ids)
    pos_scores = np.sum(e1 * e2, axis=1)
    neg_scores = []
    tries = 0
    while len(neg_scores) < min(n_neg_samples, n * n) and tries < n_neg_samples * 10:
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        tries += 1
        if i == j:
            continue
        if listing_ids[i] == listing_ids[j]:
            continue
        neg_scores.append(float(np.dot(e1[i], e2[j])))
    y = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    s = np.concatenate([pos_scores, np.array(neg_scores)])
    return float(roc_auc_score(y, s))


def cross_shop_high_similarity_pairs(
    e1: np.ndarray,
    e2: np.ndarray,
    listing_ids: np.ndarray,
    shop_ids: np.ndarray,
    top_k: int = 50,
    min_cos: float = 0.95,
) -> list[tuple[int, int, float]]:
    """Different shop_id, high cosine between some cross pair (e1[i] vs e2[j])."""
    sim = e1 @ e2.T
    n = sim.shape[0]
    flat: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if listing_ids[i] == listing_ids[j]:
                continue
            if shop_ids[i] == shop_ids[j]:
                continue
            c = float(sim[i, j])
            if c >= min_cos:
                flat.append((i, j, c))
    flat.sort(key=lambda x: -x[2])
    return flat[:top_k]


def save_confusion_contact_sheet(
    hf_ds,
    e1: np.ndarray,
    e2: np.ndarray,
    listing_ids: np.ndarray,
    out_path: str,
    top_n: int = 20,
) -> None:
    """Top similar (i,j) with i!=j and different listing_id; save grid of image pairs."""
    from dinov2_finetune.data import pil_from_row_cell

    sim = e1 @ e2.T
    n = sim.shape[0]
    pairs: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if listing_ids[i] == listing_ids[j]:
                continue
            pairs.append((i, j, float(sim[i, j])))
    pairs.sort(key=lambda x: -x[2])
    pairs = pairs[:top_n]

    fig, axes = plt.subplots(len(pairs), 2, figsize=(6, 2.8 * max(1, len(pairs))))
    if len(pairs) == 1:
        axes = np.array([axes])
    for k, (i, j, sc) in enumerate(pairs):
        im1 = pil_from_row_cell(hf_ds[i]["image_1"])
        im2 = pil_from_row_cell(hf_ds[j]["image_2"])
        axes[k, 0].imshow(im1)
        axes[k, 0].set_title(f"query listing {listing_ids[i]}")
        axes[k, 0].axis("off")
        axes[k, 1].imshow(im2)
        axes[k, 1].set_title(f"gallery listing {listing_ids[j]}  cos={sc:.3f}")
        axes[k, 1].axis("off")
    plt.tight_layout()
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


def run_eval_bundle(
    model: Dinov2EmbeddingModel,
    test_ds,
    device: torch.device,
    batch_size: int = 64,
    use_head: bool = True,
    num_workers: int = 0,
    confusion_path: Optional[str] = None,
    return_embeddings: bool = False,
) -> dict[str, float] | Tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    tform = build_eval_transform(224)
    loader = DataLoader(
        EvalPairDataset(test_ds, tform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    e1, e2, lids = embed_loader(model, loader, device, use_head=use_head)
    m = retrieval_metrics(e1, e2)
    m["ROC_AUC"] = roc_auc_cosine(e1, e2, lids)

    if confusion_path:
        save_confusion_contact_sheet(test_ds, e1, e2, lids, confusion_path)

    if return_embeddings:
        return m, e1, e2, lids
    return m


def per_keyword_metrics(
    hf_ds,
    e1: np.ndarray,
    e2: np.ndarray,
    lids: np.ndarray,
) -> dict[str, dict[str, float]]:
    """R@k, MRR, ROC-AUC per `keyword_seed` value; includes `n` count per key."""
    if "keyword_seed" not in hf_ds.column_names:
        raise ValueError("per_keyword requires a keyword_seed column in the dataset")
    keywords = [str(x) for x in hf_ds["keyword_seed"]]
    idx_by_kw: dict[str, list[int]] = defaultdict(list)
    for i, kw in enumerate(keywords):
        idx_by_kw[kw].append(i)

    out: dict[str, dict[str, float]] = {}
    for kw, ix in sorted(idx_by_kw.items(), key=lambda x: x[0]):
        sub_e1 = e1[ix]
        sub_e2 = e2[ix]
        sub_lids = lids[ix]
        n = len(ix)
        row: dict[str, float] = {"n": float(n)}
        if n == 0:
            continue
        rm = retrieval_metrics(sub_e1, sub_e2)
        row.update(rm)
        try:
            if n >= 2:
                row["ROC_AUC"] = roc_auc_cosine(sub_e1, sub_e2, sub_lids)
            else:
                row["ROC_AUC"] = float("nan")
        except ValueError:
            row["ROC_AUC"] = float("nan")
        out[kw] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "test"])
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Load this HF dataset path directly (all rows); skips train/val/test split.",
    )
    parser.add_argument(
        "--per_keyword",
        action="store_true",
        help="Also print metrics grouped by keyword_seed (requires column on dataset).",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    import yaml

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "configs", "stage0_baseline.yaml"
    )
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(
        args.device
        or (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    )

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.dataset_path:
        eval_split = load_etsy_pairs(args.dataset_path, root)
    else:
        ds = load_etsy_pairs(cfg["dataset_path"], root)
        splits = split_by_listing_id(
            ds,
            cfg.get("train_ratio", 0.8),
            cfg.get("val_ratio", 0.1),
            cfg.get("test_ratio", 0.1),
            cfg.get("split_seed", 42),
        )
        eval_split = splits[args.split]

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = Dinov2EmbeddingModel(
        model_name=cfg["model_name"],
        head_hidden=cfg.get("head_hidden", 512),
        head_out=cfg.get("head_out", 256),
        use_lora=cfg.get("use_lora", False),
        lora_r=cfg.get("lora_r", 8),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        lora_target_modules=cfg.get("lora_target_modules"),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)

    use_head = ckpt.get("use_head", True)
    if args.per_keyword:
        metrics, e1, e2, lids = run_eval_bundle(
            model,
            eval_split,
            device,
            batch_size=cfg.get("eval_batch_size", 64),
            use_head=use_head,
            return_embeddings=True,
        )
        print("overall", metrics)
        by_kw = per_keyword_metrics(eval_split, e1, e2, lids)
        print("per_keyword", by_kw)
    else:
        metrics = run_eval_bundle(
            model,
            eval_split,
            device,
            batch_size=cfg.get("eval_batch_size", 64),
            use_head=use_head,
        )
        print(metrics)


if __name__ == "__main__":
    main()
