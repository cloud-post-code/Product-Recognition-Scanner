# DINOv2 fine-tuning for Etsy duplicate detection

This package fine-tunes **DINOv2** (`facebook/dinov2-small`, ViT-S/14) on paired listing images so that two photos of the **same** Etsy listing map to nearby embeddings and **different** listings map farther apart. Evaluation uses retrieval **R@1 / R@5 / R@10**, **MRR**, and **ROC-AUC** on a held-out test split (split by `listing_id`, never by row only).

## Dataset

Place the Hugging Face dataset produced by `scripts/build_dataset.py` under `data/datasets/etsy_image_pairs/` (default), or keep the root symlink `etsy_image_pairs/` → that folder, or set `dataset_path` in YAML. Each row has `image_1`, `image_2`, `listing_id`, etc.

## Stages (configs under `dinov2_finetune/configs/`)

| Stage | Config | Idea |
|--------|--------|------|
| 0 | `stage0_baseline.yaml` | Frozen DINOv2 CLS only (no training); establishes a floor. |
| 1 | `stage1_probe.yaml` | Train projection head only; NT-Xent loss. Sweep: `python dinov2_finetune/sweep_stage1.py`. |
| 2 | `stage2_partial.yaml` | Unfreeze last 2 ViT blocks + head; lower LR on backbone. |
| 3 | `stage3_lora.yaml` | LoRA on attention Q/K/V + head. |
| 4 | `stage4_hardneg.yaml` | Mine hard negatives (FAISS), supervised contrastive retrain. Set `init_checkpoint` and optionally `mine_checkpoint`. |

## Commands

From the **project root** (`untitled folder 2/`):

```bash
pip install -r requirements.txt

# Stage 0 — baseline eval only
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage0_baseline.yaml

# Stage 1 — single run (edit YAML or use --override)
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage1_probe.yaml

# Stage 1 — full 2×2×2 sweep
python dinov2_finetune/sweep_stage1.py

# Stage 2–4 — set init_checkpoint in YAML to previous run’s `checkpoint.pt`, then:
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage2_partial.yaml
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage3_lora.yaml
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage4_hardneg.yaml
```

**Stage 4 notes:** Mining embeds every train `image_1` once, then builds a similarity index (on macOS the numpy backend is used instead of FAISS). Training uses **batched** negative forwards and a tqdm bar (`Stage4 train`); the first epoch is still slower than Stage 3 because each step includes extra negatives. Run logs store a **lightweight** dataset fingerprint (shard size + mtime) by default; set `DINOV2_DATASET_ARROW_SHA256=1` to embed full SHA256 of every Arrow shard (slow on multi‑GB datasets).

Eval only:

```bash
python -m dinov2_finetune.evaluate --checkpoint results/runs/<id>__stage/checkpoint.pt --config dinov2_finetune/configs/stage1_probe.yaml
```

### 1K fresh holdout (disjoint listing_ids from `etsy_image_pairs/`)

Build 1000 new pairs with balanced keyword round-robin, excluding every `listing_id` already in `etsy_image_pairs/`:

```bash
export ETSY_KEYSTRING=... ETSY_SHARED_SECRET=...
./scripts/holdout/build_holdout_1k.sh
python3 scripts/holdout/verify_holdout_1k.py
./scripts/holdout/eval_holdout_1k.sh
```

Or use `python3 build_dataset.py` with `ETSY_TARGET_PAIRS=1000`, `ETSY_OUTPUT_DIR=etsy_image_pairs_holdout_1k` (or `data/datasets/etsy_image_pairs_holdout_1k`), `ETSY_EXCLUDE_DATASET_DIR=etsy_image_pairs`, `ETSY_BALANCED_KEYWORDS=1`. Paste overall + per-keyword metrics from the evaluate output into `results/EXPERIMENTS.md`.

### Ten extra 1K holdouts (disjoint batches, balanced labels)

Build ten additional 1000-pair folders `etsy_image_pairs_holdout_1k_batch01` … `batch10` (under `data/datasets/` with root symlinks), each excluding the main set, the original `etsy_image_pairs_holdout_1k`, and every prior batch (comma-separated `ETSY_EXCLUDE_DATASET_DIR` is supported in `scripts/build_dataset.py`):

```bash
export ETSY_KEYSTRING=... ETSY_SHARED_SECRET=...
./scripts/holdout/build_holdout_10x1k_batches.sh
python3 scripts/holdout/verify_holdout_batches.py
python3 scripts/holdout/verify_holdout_batches.py --print-summary   # markdown rows for results/EXPERIMENTS.md
./scripts/holdout/eval_holdout_batches.sh   # optional: path/to/checkpoint.pt config.yaml
```

**Merged 11K holdout:** with all of the above on disk, `./merge_all_holdouts.sh` writes `data/datasets/etsy_image_pairs_holdout_all_11k` (root symlink `etsy_image_pairs_holdout_all_11k/`) with an extra `holdout_split` column (`holdout_1k`, `batch01` … `batch10`). Use one path in `dataset_path` or `evaluate` instead of eleven.

Embed one image:

```python
from dinov2_finetune.embed import embed_listing
v = embed_listing("photo.jpg", "results/runs/.../checkpoint.pt")
```

## Outputs

- **Runs:** `results/runs/<timestamp>__<stage>/` — `run.jsonl`, `checkpoint.pt`, `confusion_*.png`. (Configs may still use `dinov2_finetune/runs/...`; that path is a symlink to the same folder.)
- **Log:** `results/EXPERIMENTS.md` — appended after each run (also linked from `dinov2_finetune/EXPERIMENTS.md`).

## Method (short)

1. Split **listings** 80/10/10 so the same `listing_id` never appears in train and test.
2. **Training:** SimCLR-style augmentations on `image_1` and `image_2`; NT-Xent between batch anchors and positives (in-batch negatives).
3. **Metrics:** For each test query (`image_1` embedding), retrieve among all test `image_2` embeddings; check rank of the true partner. ROC-AUC contrasts cosine scores of true pairs vs random cross-listing pairs.

```mermaid
flowchart LR
    pairs[Etsy_pairs] --> split[Split_by_listing_id]
    split --> train[Train]
    train --> aug[Augment]
    aug --> dino[DINOv2]
    dino --> head[Projection_head]
    head --> loss[NT_Xent]
```
