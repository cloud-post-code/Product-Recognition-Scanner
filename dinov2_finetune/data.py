"""Load HF `etsy_image_pairs` dataset, split by listing_id, SimCLR-style augmentations."""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from PIL import Image
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import WeightedRandomSampler
from torchvision import transforms


def _resolve_dataset_path(path: str, project_root: Optional[str] = None) -> str:
    import os

    if os.path.isabs(path):
        return path
    root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, path)


def _normalize_dataset_paths(dataset_path: str | Sequence[str]) -> list[str]:
    if isinstance(dataset_path, str):
        parts = [x.strip() for x in dataset_path.replace(";", ",").split(",")]
        return [x for x in parts if x]
    return [str(x).strip() for x in dataset_path if str(x).strip()]


def load_etsy_pairs(dataset_path: str | Sequence[str], project_root: Optional[str] = None) -> Dataset:
    paths = _normalize_dataset_paths(dataset_path)
    if not paths:
        raise ValueError("dataset_path must contain at least one path")
    resolved = [_resolve_dataset_path(p, project_root) for p in paths]
    datasets = [load_from_disk(p) for p in resolved]
    if len(datasets) == 1:
        return datasets[0]
    return concatenate_datasets(datasets)


def make_keyword_weighted_sampler(
    hf_ds: Dataset,
    weak_keywords: Sequence[str],
    weak_weight: float = 3.0,
) -> WeightedRandomSampler:
    weak = {str(k).strip() for k in weak_keywords if str(k).strip()}
    if "keyword_seed" not in hf_ds.column_names:
        raise ValueError("category weighting requires `keyword_seed` in dataset")
    weights = []
    for kw in hf_ds["keyword_seed"]:
        w = float(weak_weight) if str(kw) in weak else 1.0
        weights.append(w)
    t = torch.tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights=t, num_samples=len(weights), replacement=True)


def split_by_listing_id(
    ds: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> DatasetDict:
    """Split rows so each listing_id appears in exactly one split."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    listing_ids = np.array(ds["listing_id"], dtype=np.int64)
    unique = np.unique(listing_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    train_ids = set(unique[:n_train].tolist())
    val_ids = set(unique[n_train : n_train + n_val].tolist())
    test_ids = set(unique[n_train + n_val :].tolist())

    def pick(mask: list[bool]) -> Dataset:
        return ds.select([i for i, m in enumerate(mask) if m])

    train_mask = [int(lid) in train_ids for lid in listing_ids]
    val_mask = [int(lid) in val_ids for lid in listing_ids]
    test_mask = [int(lid) in test_ids for lid in listing_ids]

    return DatasetDict(
        train=pick(train_mask),
        validation=pick(val_mask),
        test=pick(test_mask),
    )


def build_train_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def pil_from_row_cell(cell: Any) -> Image.Image:
    """HF Image column may be PIL, dict, or path."""
    if isinstance(cell, Image.Image):
        return cell.convert("RGB")
    if isinstance(cell, dict) and "bytes" in cell and cell["bytes"]:
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    if isinstance(cell, dict) and cell.get("path"):
        return Image.open(cell["path"]).convert("RGB")
    raise TypeError(f"Unsupported image cell type: {type(cell)}")


class PairContrastiveDataset(TorchDataset):
    """Two augmented views of image_1 and image_2 for NT-Xent."""

    def __init__(
        self,
        hf_ds: Dataset,
        transform: transforms.Compose,
        anchor_key: str = "image_1",
        positive_key: str = "image_2",
    ) -> None:
        self.hf_ds = hf_ds
        self.transform = transform
        self.anchor_key = anchor_key
        self.positive_key = positive_key

    def __len__(self) -> int:
        return len(self.hf_ds)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.hf_ds[idx]
        a = pil_from_row_cell(row[self.anchor_key])
        p = pil_from_row_cell(row[self.positive_key])
        return {
            "anchor": self.transform(a),
            "positive": self.transform(p),
            "listing_id": int(row["listing_id"]),
        }


@dataclass
class HardNegativeIndex:
    """Per training row: indices of other rows whose image_1 is a hard negative."""

    row_to_hard_indices: list[list[int]]


class HardNegativePairDataset(TorchDataset):
    """Anchor, positive, and K extra negative images (image_1 from hard rows)."""

    def __init__(
        self,
        hf_ds: Dataset,
        transform: transforms.Compose,
        hard: HardNegativeIndex,
        neg_transform: Optional[transforms.Compose] = None,
        k: int = 4,
    ) -> None:
        self.hf_ds = hf_ds
        self.transform = transform
        self.neg_transform = neg_transform or transform
        self.hard = hard
        self.k = k

    def __len__(self) -> int:
        return len(self.hf_ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.hf_ds[idx]
        a = pil_from_row_cell(row["image_1"])
        p = pil_from_row_cell(row["image_2"])
        negs: list[torch.Tensor] = []
        hard_list = self.hard.row_to_hard_indices[idx][: self.k]
        for j in hard_list:
            nrow = self.hf_ds[j]
            nimg = pil_from_row_cell(nrow["image_1"])
            negs.append(self.neg_transform(nimg))
        # pad if not enough hard negs
        while len(negs) < self.k:
            r = random.randint(0, len(self.hf_ds) - 1)
            if r == idx:
                continue
            nrow = self.hf_ds[r]
            negs.append(self.neg_transform(pil_from_row_cell(nrow["image_1"])))
        return {
            "anchor": self.transform(a),
            "positive": self.transform(p),
            "negatives": torch.stack(negs[: self.k], dim=0),
            "listing_id": int(row["listing_id"]),
        }


class EvalPairDataset(TorchDataset):
    """Deterministic crops for retrieval / ROC metrics."""

    def __init__(
        self,
        hf_ds: Dataset,
        transform: transforms.Compose,
    ) -> None:
        self.hf_ds = hf_ds
        self.transform = transform

    def __len__(self) -> int:
        return len(self.hf_ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.hf_ds[idx]
        i1 = pil_from_row_cell(row["image_1"])
        i2 = pil_from_row_cell(row["image_2"])
        return {
            "image_1": self.transform(i1),
            "image_2": self.transform(i2),
            "listing_id": int(row["listing_id"]),
            "shop_id": int(row.get("shop_id", -1)),
        }
