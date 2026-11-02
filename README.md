# Product Recognition Scanner

Duplicate-listing detection for marketplace product photos, built by fine-tuning a vision transformer for image retrieval. Baseline frozen DINOv2 reaches R@1 0.746 on held-out Etsy listings; the staged pipeline below (projection head, partial unfreeze, LoRA, hard-negative mining) raises it to 0.836.

This repo fine-tunes **DINOv2** (`facebook/dinov2-small`, ViT-S/14) on paired Etsy listing images so two photos of the **same** listing map nearby and different listings map farther apart. Metrics: retrieval **R@1 / R@5 / R@10**, **MRR**, **ROC-AUC** on a held-out split by `listing_id`.

This file covers **setup**, **workspace layout**, **stages (configs)**, and the **method** overview. Training metrics, hypotheses, holdout tables, and run history live in **[EXPERIMENTS.md](EXPERIMENTS.md)** — keep that file updated whenever you complete new evals or stages.

---

## Quick start

From the **project root**:

```bash
pip install -r requirements.txt

# Stage 0 — baseline eval only (frozen CLS)
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage0_baseline.yaml

# Stage 1 — projection head (edit YAML or --override as needed)
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage1_probe.yaml

# Stage 1 sweep (optional)
python dinov2_finetune/sweep_stage1.py

# Stages 2–6 — init_checkpoint / mine_checkpoint already point at models/stage*_*/
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage2_partial.yaml
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage3_lora.yaml
python -m dinov2_finetune.train --config dinov2_finetune/configs/stage4_hardneg.yaml
# Stage 5 (merged holdouts) / 5b / 6 — see dinov2_finetune/configs/stage5_category.yaml, stage5b_within_kw.yaml, stage6_weakcats.yaml
```

**Stage 4 notes:** Mining embeds each train `image_1` once, then builds a similarity index (numpy on macOS instead of FAISS). First epoch is slower than Stage 3. Set `DINOV2_DATASET_ARROW_SHA256=1` for full Arrow shard hashes in logs (slow on large datasets).

New training runs write under **`models/_runs/<timestamp>__<stage>/`** so they do not overwrite **`models/stage*_*/`** checkpoints.

Eval only:

```bash
python -m dinov2_finetune.evaluate \
  --checkpoint models/stage4_hardneg/checkpoint.pt \
  --config dinov2_finetune/configs/stage4_hardneg.yaml \
  --dataset_path data/datasets/etsy_image_pairs_holdout_1k \
  --per_keyword
```

### Dataset builder

HF Arrow datasets default to **`data/datasets/etsy_image_pairs/`**:

```bash
python3 scripts/build_dataset.py   # see script header for env vars
```

### 1K fresh holdout

```bash
export ETSY_KEYSTRING=... ETSY_SHARED_SECRET=...
./scripts/holdout/build_holdout_1k.sh
python3 scripts/holdout/verify_holdout_1k.py
./scripts/holdout/eval_holdout_1k.sh
```

Or call `scripts/build_dataset.py` with `ETSY_TARGET_PAIRS=1000`, `ETSY_OUTPUT_DIR=data/datasets/etsy_image_pairs_holdout_1k`, `ETSY_EXCLUDE_DATASET_DIR=data/datasets/etsy_image_pairs`, `ETSY_BALANCED_KEYWORDS=1`.

### Ten × 1K holdout batches

```bash
./scripts/holdout/build_holdout_10x1k_batches.sh
python3 scripts/holdout/verify_holdout_batches.py
python3 scripts/holdout/verify_holdout_batches.py --print-summary
./scripts/holdout/eval_holdout_batches.sh   # optional: CKPT CFG args
```

### Merge all holdouts into one 11K dataset

```bash
python3 scripts/holdout/merge_all_holdouts.py
```

Writes `data/datasets/etsy_image_pairs_holdout_all_11k` with a `holdout_split` column.

### Embed one image

```python
from dinov2_finetune.embed import embed_listing
v = embed_listing("photo.jpg", "models/stage4_hardneg/checkpoint.pt")
```

### Aggregate per-keyword from batch eval logs

```bash
python3 scripts/eval/aggregate_per_keyword.py
```

---

## Workspace layout

```
project root/
├── README.md                 ← setup, layout, stages overview, method
├── EXPERIMENTS.md            ← metrics tables & experiment log (keep updating)
├── requirements.txt
├── scripts/
│   ├── build_dataset.py
│   ├── build_weakcats_5k.sh
│   ├── verify_weakcats_5k.py
│   ├── holdout/              build / verify / eval / merge scripts
│   └── eval/aggregate_per_keyword.py
├── dinov2_finetune/
│   ├── *.py                  train, evaluate, embed, data, loss, mining, model, track, sweep_stage1
│   └── configs/*.yaml
├── data/
│   ├── datasets/             HF Arrow trees (etsy_image_pairs*, holdouts, weakcats_5k)
│   └── exports/              etsy_image_pairs.csv, .json
├── models/
│   ├── stage0_baseline/      eval-only baseline (no checkpoint.pt)
│   ├── stage1_probe/         Test R@1 0.746 · ~90 MB checkpoint.pt
│   ├── stage2_partial/       Test R@1 0.800
│   ├── stage3_lora/          Test R@1 0.824 · strong R@5/R@10 on main split
│   ├── stage4_hardneg/       Test R@1 0.836 · primary production-ish embedding for general Etsy dedup
│   ├── stage6_weakcats/      weak-category 5K fine-tune; compare vs Stage 4 on holdouts ([EXPERIMENTS.md](EXPERIMENTS.md))
│   └── _archive/             partial runs without checkpoint.pt (reference only)
└── logs/
    ├── *.log                 dataset build / training traces
    └── holdout_batch_evals/  batch01–10 logs + aggregate_per_keyword.json
```

---

## Directory reference

| Area | Path | Contents |
|------|------|----------|
| Docs | `EXPERIMENTS.md` | Living experiment log (metrics, hypotheses, next steps) |
| Data | `data/datasets/` | Hugging Face `etsy_image_pairs*` folders |
| Exports | `data/exports/` | Tabular `etsy_image_pairs.csv`, `.json` |
| Scripts | `scripts/` | Dataset build, holdout pipelines, eval helpers |
| Code | `dinov2_finetune/` | Package + YAML configs |
| Models | `models/stage*_*/` | Canonical `checkpoint.pt`, `run.jsonl`, confusion PNGs |
| New runs | `models/_runs/` | Timestamped training outputs |
| Logs | `logs/` | Build/train logs; `logs/holdout_batch_evals/` for retrieval batch runs |

---

## Stages (configs)

| Stage | Config | Idea |
|-------|--------|------|
| 0 | `stage0_baseline.yaml` | Frozen DINOv2 CLS eval |
| 1 | `stage1_probe.yaml` | Train projection head; optional `sweep_stage1.py` |
| 2 | `stage2_partial.yaml` | Unfreeze last 2 blocks + head |
| 3 | `stage3_lora.yaml` | LoRA on Q/K/V + head |
| 4 | `stage4_hardneg.yaml` | Mined hard negatives |
| 5 | `stage5_category.yaml` | Merged disjoint holdouts + category weighting |
| 5b | `stage5b_within_kw.yaml` | Short within-keyword refine |
| 6 | `stage6_weakcats.yaml` | 5K weak-category fine-tune |

---

## Method (short)

1. Split **listings** 80/10/10 so the same `listing_id` never appears in train and test.
2. **Training:** SimCLR-style augmentations on `image_1` and `image_2`; NT-Xent between anchors and positives (in-batch negatives).
3. **Metrics:** For each test query embedding, retrieve among test partners; ROC-AUC uses random cross-listing negatives.

```mermaid
flowchart LR
    pairs[Etsy_pairs] --> split[Split_by_listing_id]
    split --> train[Train]
    train --> aug[Augment]
    aug --> dino[DINOv2]
    dino --> head[Projection_head]
    head --> loss[NT_Xent]
```

---

## Experiment log

Hypotheses, per-stage metrics, holdout tables, and **next steps** are documented in **[EXPERIMENTS.md](EXPERIMENTS.md)**. Treat that file as the continuously updated record whenever you finish training runs or evaluations.

Machine-readable traces remain `models/<stage>/run.jsonl` (canonical checkpoints) or `models/_runs/<timestamp>__<stage>/run.jsonl` (ad-hoc runs).

## License

MIT
