"""FAISS-based hard negative mining on train split."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import faiss
except ImportError:
    faiss = None  # type: ignore

# faiss-cpu can SIGSEGV on some macOS/arm64 builds; numpy fallback is fine at ~8k rows.
_backend = os.environ.get("DINOV2_MINING_BACKEND", "").lower()
if _backend == "numpy":
    faiss = None
elif _backend != "faiss" and sys.platform == "darwin" and faiss is not None:
    faiss = None  # default: avoid faiss on macOS; set DINOV2_MINING_BACKEND=faiss to force

from dinov2_finetune.data import EvalPairDataset, HardNegativeIndex, build_eval_transform
from dinov2_finetune.model import Dinov2EmbeddingModel


def _l2_normalize_rows(x: np.ndarray) -> None:
    """In-place row L2 normalization (replaces faiss.normalize_L2 when faiss is disabled)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    np.divide(x, np.maximum(norms, 1e-12), out=x)


@torch.no_grad()
def embed_all_image1(
    model: Dinov2EmbeddingModel,
    hf_ds,
    device: torch.device,
    batch_size: int,
    use_head: bool,
) -> np.ndarray:
    tform = build_eval_transform(224)
    loader = DataLoader(
        EvalPairDataset(hf_ds, tform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model.eval()
    outs = []
    for batch in tqdm(loader, desc="Mine embed", leave=False):
        x1 = batch["image_1"].to(device)
        z1, h1 = model(x1, normalize_head=use_head)
        o = h1 if use_head else F.normalize(z1, dim=-1)
        outs.append(o.cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def build_hard_negative_index(
    embeddings: np.ndarray,
    listing_ids: np.ndarray,
    k: int = 4,
    same_keyword: bool = False,
    keyword_ids: np.ndarray | None = None,
) -> HardNegativeIndex:
    """For each row i, return k indices j with different listing_id, nearest by inner product."""
    n, d = embeddings.shape
    x = embeddings.astype(np.float32)
    _l2_normalize_rows(x)
    kw = np.asarray(keyword_ids) if keyword_ids is not None else None
    if same_keyword and kw is None:
        raise ValueError("same_keyword=True requires keyword_ids")
    if faiss is None:
        # Numpy fallback (no faiss): vectorized top-k per row; avoid Python loops over O(n²) pairs.
        print(
            f"[mining] Building hard-negative index (numpy): n={n}, d={d}, k={k} — "
            f"computing {n}×{n} similarity matrix (~{(n * n * 4) / (1024**2):.0f} MiB)…",
            flush=True,
        )
        sim = (x @ x.T).astype(np.float32)
        np.fill_diagonal(sim, -np.inf)
        lid = np.asarray(listing_ids)
        row_to_hard: list[list[int]] = []
        kk = min(k, max(0, n - 1))
        for i in range(n):
            row = sim[i].copy()
            row[lid == lid[i]] = -np.inf
            if same_keyword and kw is not None:
                row[kw != kw[i]] = -np.inf
            row[i] = -np.inf
            if kk < 1:
                picked: list[int] = []
            else:
                idx = np.argpartition(-row, kk - 1)[:kk]
                picked = [int(j) for j in idx if np.isfinite(row[j])]
            attempts = 0
            max_attempts = max(50 * n, k * 100)
            while len(picked) < k and attempts < max_attempts:
                attempts += 1
                r = int(np.random.randint(0, n))
                if r == i or r in picked:
                    continue
                if lid[r] == lid[i]:
                    continue
                if same_keyword and kw is not None and kw[r] != kw[i]:
                    continue
                picked.append(r)
            j = 0
            while len(picked) < k and j < n:
                if j == i or j in picked or lid[j] == lid[i]:
                    j += 1
                    continue
                if same_keyword and kw is not None and kw[j] != kw[i]:
                    j += 1
                    continue
                picked.append(j)
                j += 1
            row_to_hard.append(picked[:k])
        return HardNegativeIndex(row_to_hard_indices=row_to_hard)

    index = faiss.IndexFlatIP(d)
    index.add(x)
    row_to_hard: list[list[int]] = []
    search_k = min(n, max(k * 20, k + 50))
    _, I = index.search(x, search_k)
    for i in range(n):
        picked: list[int] = []
        for j in I[i]:
            if j < 0:
                continue
            if j == i:
                continue
            if listing_ids[j] == listing_ids[i]:
                continue
            if same_keyword and kw is not None and kw[j] != kw[i]:
                continue
            picked.append(int(j))
            if len(picked) >= k:
                break
        # pad with random if needed
        while len(picked) < k:
            r = np.random.randint(0, n)
            if r == i or r in picked:
                continue
            if listing_ids[r] == listing_ids[i]:
                continue
            if same_keyword and kw is not None and kw[r] != kw[i]:
                continue
            picked.append(int(r))
        row_to_hard.append(picked[:k])
    return HardNegativeIndex(row_to_hard_indices=row_to_hard)
