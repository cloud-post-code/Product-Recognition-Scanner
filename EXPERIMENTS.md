# Experiments — DINOv2 Etsy duplicate detection

**Living document:** Append or revise this file whenever you finish a training run, evaluation, holdout build, or sweep. Do **not** duplicate long metric tables in [README.md](README.md); keep procedural docs there and keep evolving results here.

**Project overview:** [README.md](README.md)

---

**Repo layout:** HF datasets live under `data/datasets/`. Canonical tuned weights are under `models/stage*_*/`; ad‑hoc training runs write to `models/_runs/<timestamp>__<stage>/`. Holdout batch eval logs: `logs/holdout_batch_evals/`. This experiment section was migrated from the former `results/EXPERIMENTS.md`.

Dataset: `etsy_image_pairs` · Split: 80% train / 10% val / 10% test by `listing_id` · `split_seed: 42` · Model: `facebook/dinov2-small` · Metrics: retrieval on val/test + ROC-AUC (random cross-listing negatives; see `evaluate.py`).

## Hypotheses by stage

| Stage | Model folder | Hypothesis |
|-------|------------|------------|
| **0** | `models/stage0_baseline` | Out-of-the-box DINOv2 is already a non-trivial dedup embedding model. |
| **1** | `models/stage1_probe` | A small trainable head learns Etsy-specific similarity without disturbing DINOv2. |
| **2** | `models/stage2_partial` | Adapting the last attention blocks captures Etsy-specific texture and material cues. |
| **3** | `models/stage3_lora` | Low-rank adapters adapt the full backbone efficiently (<1% params), suitable for MPS. |
| **4** | `models/stage4_hardneg` | Hard negatives sharpen the decision boundary vs easy in-batch negatives. |

---

## Stage 0 — baseline (eval only)

**Run:** `20260420_025704__stage0` · No training epochs (frozen CLS, projection head ignored for eval).

### Test

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.698 | 0.806 | 0.858 | 0.7506 | 0.9712 |

---

## Stage 1 — projection head only

**Run:** `20260420_025919__stage1` · Init: pretrained DINOv2 + random head · `epochs: 10`, `batch_size: 128`, `lr: 1e-3`, NT-Xent `temperature: 0.07`, early stop patience **3** on `val_r1`.

### Validation (per epoch)

| Epoch | train_loss | Val R@1 | Val R@5 | Val R@10 | Val MRR | Val ROC-AUC | wall_s |
|------:|-----------:|--------:|--------:|---------:|--------:|------------:|-------:|
| 0 | 1.0121 | 0.740 | 0.847 | 0.896 | 0.7904 | 0.9898 | 288.3 |
| 1 | 0.5870 | 0.748 | 0.867 | 0.913 | 0.8040 | 0.9923 | 277.1 |
| 2 | 0.4142 | 0.773 | 0.884 | 0.918 | 0.8237 | 0.9914 | 279.3 |
| 3 | 0.3142 | 0.773 | 0.884 | 0.916 | 0.8256 | 0.9918 | 283.5 |
| 4 | 0.2515 | 0.774 | 0.890 | 0.926 | 0.8281 | 0.9930 | 285.5 |
| 5 | 0.2170 | 0.776 | 0.891 | 0.930 | 0.8301 | 0.9928 | 282.9 |
| 6 | 0.1890 | 0.780 | 0.898 | 0.926 | 0.8333 | 0.9923 | 285.7 |
| 7 | 0.1712 | 0.780 | 0.899 | 0.929 | 0.8336 | 0.9927 | 282.8 |
| 8 | 0.1600 | **0.782** | 0.901 | 0.931 | 0.8359 | 0.9927 | 282.0 |
| 9 | 0.1544 | 0.781 | 0.901 | 0.931 | 0.8353 | 0.9927 | 284.2 |

### Test (best val checkpoint restored)

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.746 | 0.881 | 0.923 | 0.8059 | 0.9882 |

**Checkpoint:** `models/stage1_probe/checkpoint.pt`

---

## Stage 2 — last 2 ViT blocks + head

**Run:** `20260420_040104__stage2` · Init: Stage 1 checkpoint · `epochs: 10` (max), `batch_size: 64`, backbone `1e-5` / head `1e-4`, early stop patience **3** — stopped after **epoch 7** (8 epochs logged).

### Validation (per epoch)

| Epoch | train_loss | Val R@1 | Val R@5 | Val R@10 | Val MRR | Val ROC-AUC | wall_s |
|------:|-----------:|--------:|--------:|---------:|--------:|------------:|-------:|
| 0 | 0.0842 | 0.804 | 0.906 | 0.935 | 0.8500 | 0.9935 | 321.9 |
| 1 | 0.0779 | 0.807 | 0.912 | 0.944 | 0.8542 | 0.9945 | 323.3 |
| 2 | 0.0744 | 0.814 | 0.918 | 0.947 | 0.8596 | 0.9944 | 324.3 |
| 3 | 0.0614 | 0.813 | 0.916 | 0.949 | 0.8609 | 0.9942 | 714.1 |
| 4 | 0.0538 | **0.827** | 0.923 | 0.945 | 0.8684 | 0.9942 | 361.1 |
| 5 | 0.0532 | 0.825 | 0.920 | 0.948 | 0.8680 | 0.9946 | 362.8 |
| 6 | 0.0514 | **0.827** | 0.918 | 0.947 | 0.8685 | 0.9944 | 401.1 |
| 7 | 0.0445 | **0.827** | 0.921 | 0.948 | 0.8689 | 0.9944 | 363.4 |

### Test (best val checkpoint restored)

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.800 | 0.917 | 0.949 | 0.8515 | 0.9905 |

**Checkpoint:** `models/stage2_partial/checkpoint.pt`

---

## Stage 3 — LoRA on Q/K/V + head

**Run:** `20260420_052904__stage3` · Init: Stage 2 checkpoint · LoRA `r=8`, `alpha=16`, targets `query`/`key`/`value` · `epochs: 15`, `batch_size: 64`, `lr: 2e-4`, early stop patience **4** — completed **all 15** epochs.

### Validation (per epoch)

| Epoch | train_loss | Val R@1 | Val R@5 | Val R@10 | Val MRR | Val ROC-AUC | wall_s |
|------:|-----------:|--------:|--------:|---------:|--------:|------------:|-------:|
| 0 | 0.0727 | 0.802 | 0.906 | 0.935 | 0.8504 | 0.9934 | 644.5 |
| 1 | 0.0654 | 0.816 | 0.911 | 0.938 | 0.8596 | 0.9936 | 882.7 |
| 2 | 0.0577 | 0.823 | 0.913 | 0.947 | 0.8651 | 0.9940 | 1076.1 |
| 3 | 0.0543 | 0.822 | 0.915 | 0.943 | 0.8652 | 0.9944 | 787.2 |
| 4 | 0.0521 | 0.827 | 0.915 | 0.949 | 0.8687 | 0.9944 | 1134.4 |
| 5 | 0.0487 | 0.832 | 0.918 | 0.947 | 0.8725 | 0.9942 | 693.4 |
| 6 | 0.0429 | 0.836 | 0.919 | 0.953 | 0.8740 | 0.9947 | 753.9 |
| 7 | 0.0375 | 0.836 | 0.919 | 0.955 | 0.8752 | 0.9951 | 677.0 |
| 8 | 0.0376 | 0.836 | 0.921 | 0.953 | 0.8760 | 0.9947 | 692.5 |
| 9 | 0.0369 | 0.842 | 0.921 | 0.950 | 0.8792 | 0.9950 | 674.2 |
| 10 | 0.0340 | 0.842 | 0.921 | 0.949 | 0.8787 | 0.9948 | 695.1 |
| 11 | 0.0332 | 0.844 | 0.922 | 0.951 | 0.8798 | 0.9949 | 731.5 |
| 12 | 0.0313 | 0.844 | 0.922 | 0.951 | 0.8798 | 0.9949 | 647.7 |
| 13 | 0.0343 | **0.845** | 0.922 | 0.951 | **0.8802** | 0.9950 | 668.2 |
| 14 | 0.0324 | 0.844 | 0.922 | 0.951 | 0.8796 | 0.9950 | 713.7 |

### Test (best val checkpoint restored)

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.824 | 0.927 | 0.951 | 0.8701 | 0.9912 |

**Checkpoint:** `models/stage3_lora/checkpoint.pt`

---

## Stage 4 — mined hard negatives + supervised contrastive finetune

**Run:** `20260422_021232__stage4` · Init: Stage 3 checkpoint · Same LoRA/head as Stage 3 · Mined **K=2** hard negatives per train row (nearest `image_1` by cosine similarity among different `listing_id`s; numpy index over 8K train rows) · `batch_size: 32`, `lr: 1e-4`, supervised contrastive loss with mined negatives, `temperature: 0.07` · early stop patience **3** on `val_r1` — stopped after **epoch 3** (4 epochs logged).

**MPS note:** The default YAML pair (`batch_size: 64`, `hard_negatives_k: 4`) hit MPS OOM on this machine. The logged run used `--override batch_size=32 hard_negatives_k=2` so each step stays within memory while keeping the same recipe class; on CUDA you can likely use the YAML defaults.

### Validation (per epoch)

| Epoch | train_loss | Val R@1 | Val R@5 | Val R@10 | Val MRR | Val ROC-AUC | wall_s |
|------:|-----------:|--------:|--------:|---------:|--------:|------------:|-------:|
| 0 | 0.3749 | **0.849** | 0.930 | 0.942 | 0.8847 | 0.9937 | 1244.2 |
| 1 | 0.2890 | **0.849** | 0.928 | 0.936 | 0.8837 | 0.9921 | 2297.4 |
| 2 | 0.2321 | 0.841 | 0.923 | 0.937 | 0.8782 | 0.9912 | 2974.1 |
| 3 | 0.2087 | 0.845 | 0.923 | 0.936 | 0.8799 | 0.9909 | 3270.2 |

### Test (best val checkpoint restored)

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.836 | 0.920 | 0.941 | 0.8771 | 0.9895 |

**Checkpoint:** `models/stage4_hardneg/checkpoint.pt`

---

## Held-out test — summary across stages

| Stage | Test R@1 | Test R@5 | Test R@10 | Test MRR | Test ROC-AUC |
|-------|----------|------------|------------|----------|----------------|
| 0 | 0.698 | 0.806 | 0.858 | 0.7506 | 0.9712 |
| 1 | 0.746 | 0.881 | 0.923 | 0.8059 | 0.9882 |
| 2 | 0.800 | 0.917 | 0.949 | 0.8515 | 0.9905 |
| 3 | 0.824 | **0.927** | **0.951** | 0.8701 | **0.9912** |
| 4 | **0.836** | 0.920 | 0.941 | **0.8771** | 0.9895 |

**Note:** **Stage 4** improves test **R@1** and **MRR** vs Stage 3; Stage 3 still leads **R@5**, **R@10**, and **ROC-AUC** on this split. Treat **ROC-AUC** as an easier auxiliary score (random negatives); see `evaluate.py`.

**Comparability:** Rows **0–4** are evaluated on the **same** test split derived from the original **`etsy_image_pairs`** 10K dataset. **Stage 6** in-distribution “test” metrics are on a **different** split (**`etsy_image_pairs_weakcats_5k`** only). Do **not** put Stage 6 test R@1/R@5 in the row above beside Stages 0–4; see § **Stage 6 — weak-category 5K fine-tune** below. Cross-run comparison to prior work should use **holdout 1K** / **batch09** rows in that section (same eval sets as Stage 4).

### Step 4 results (quick reference)

| Evaluation set | R@1 | R@5 | R@10 | MRR | ROC-AUC |
|----------------|-----|-----|------|-----|---------|
| Held-out test (from Stage 4 section) | 0.836 | 0.920 | 0.941 | 0.8771 | 0.9895 |
| Fresh holdout 1K (`etsy_image_pairs_holdout_1k`) | 0.790 | 0.886 | 0.908 | 0.8346 | 0.9872 |


### Why Stage 3 matches listings better (in plain terms)

The job is to look at **two photos** and decide whether they show the **same Etsy listing**—same mug, same ring, same print—not merely “both are mugs” or “both look beige.”

**Before this last round of training**, the system already knew a lot: it had learned a dedicated “similarity” layer on top of the image model, and it had already adjusted the deeper part of the vision model so Etsy photos (textures, materials, how things are lit and cropped) were handled more sensibly than raw internet-pretrained weights alone.

**This Stage adds another pass** that keeps that solid base but keeps teaching the same lesson with a lighter touch: when two images are truly the same product, lean on what stays the same across the pair—the **shape of the object**, **surface and material**, **distinctive details** (engraving, pattern, hardware, label)—and treat as less important the things that often change between photos of one listing: **background**, **angle**, **how bright or warm the shot is**, **how much of the frame** the item fills.

So the gain is less about abstract math and more about **shopping photos in the wild**: the model gets nudged toward answering “is this *the* listing?” by weighing **stable product cues** over **one-off staging**. That is why retrieval scores tick up—same-item pairs stay closer together in the comparison space, and different listings are easier to tell apart even when they look superficially similar.

---

## Stage 3 — 1K fresh holdout (no overlap with training 10K)

**Dataset:** `etsy_image_pairs_holdout_1k/` — 1000 pairs from the Etsy API with `ETSY_EXCLUDE_DATASET_DIR=etsy_image_pairs` (no `listing_id` from the original 10K) and `ETSY_BALANCED_KEYWORDS=1` (soft round-robin across `KEYWORD_SEEDS`). Verify: `python3 scripts/holdout/verify_holdout_1k.py`. Eval: `./scripts/holdout/eval_holdout_1k.sh`.

This run yielded pairs from **22** of the 36 `KEYWORD_SEEDS` (counts vary by how many fresh listings each seed produced before the global 1000 target).

### Overall (Stage 3 checkpoint on holdout)

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.766 | 0.883 | 0.908 | 0.8187 | 0.9824 |

**Checkpoint:** `models/stage3_lora/checkpoint.pt`

### Per `keyword_seed` (22 seeds present in holdout)

| keyword_seed | n | R@1 | R@5 | R@10 | MRR | ROC-AUC |
|----------------|--:|-----|-----|------|-----|---------|
| abstract painting | 45 | 0.844 | 0.933 | 0.978 | 0.8913 | 0.9771 |
| beaded necklace | 52 | 0.827 | 0.923 | 0.962 | 0.8734 | 0.9682 |
| botanical print | 53 | 0.849 | 0.925 | 0.962 | 0.8873 | 0.9722 |
| brass candlestick | 24 | 0.875 | 0.958 | 1.000 | 0.9167 | 0.9852 |
| ceramic mug | 29 | 0.897 | 0.931 | 0.931 | 0.9076 | 0.9127 |
| clay earrings | 47 | 0.872 | 0.957 | 0.979 | 0.9000 | 0.9664 |
| cotton tote bag | 54 | 0.667 | 0.926 | 0.944 | 0.7740 | 0.9664 |
| embroidered pillow | 21 | 0.857 | 0.952 | 0.952 | 0.9070 | 0.9378 |
| glass pendant | 66 | 0.712 | 0.879 | 0.924 | 0.7874 | 0.9645 |
| handmade pottery | 54 | 0.870 | 0.981 | 0.981 | 0.9210 | 0.9888 |
| knit scarf | 66 | 0.682 | 0.803 | 0.848 | 0.7488 | 0.9236 |
| leather wallet | 31 | 0.774 | 0.968 | 0.968 | 0.8534 | 0.9571 |
| linen throw | 15 | 0.600 | 0.933 | 1.000 | 0.7000 | 0.8862 |
| macrame wall hanging | 47 | 0.787 | 0.957 | 0.979 | 0.8663 | 0.9811 |
| minimalist poster | 39 | 0.718 | 0.949 | 1.000 | 0.8190 | 0.9777 |
| soy candle | 28 | 0.393 | 0.500 | 0.571 | 0.4614 | 0.6528 |
| sterling silver ring | 18 | 1.000 | 1.000 | 1.000 | 1.0000 | 0.9863 |
| vintage brooch | 85 | 0.788 | 0.894 | 0.918 | 0.8291 | 0.9597 |
| wall art print | 63 | 0.762 | 0.889 | 0.952 | 0.8233 | 0.9648 |
| watercolor art | 65 | 0.877 | 0.923 | 0.938 | 0.9003 | 0.9655 |
| wooden spoon | 44 | 0.773 | 0.977 | 0.977 | 0.8576 | 0.9730 |
| woven basket | 54 | 0.870 | 0.944 | 0.963 | 0.9043 | 0.9567 |

### Same holdout — Stage 4 checkpoint (`20260422_021232__stage4`)

Eval: `python3 -m dinov2_finetune.evaluate --checkpoint models/stage4_hardneg/checkpoint.pt --config dinov2_finetune/configs/stage4_hardneg.yaml --dataset_path data/datasets/etsy_image_pairs_holdout_1k --per_keyword`.

#### Overall (Stage 4 on holdout)

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.790 | 0.886 | 0.908 | 0.8346 | 0.9872 |

#### Per `keyword_seed` (22 seeds)

| keyword_seed | n | R@1 | R@5 | R@10 | MRR | ROC-AUC |
|----------------|--:|-----|-----|------|-----|---------|
| abstract painting | 45 | 0.867 | 0.956 | 0.956 | 0.9077 | 0.9877 |
| beaded necklace | 52 | 0.885 | 0.942 | 0.942 | 0.9088 | 0.9778 |
| botanical print | 53 | 0.887 | 0.943 | 0.981 | 0.9140 | 0.9803 |
| brass candlestick | 24 | 0.917 | 1.000 | 1.000 | 0.9514 | 0.9936 |
| ceramic mug | 29 | 0.897 | 0.931 | 0.931 | 0.9119 | 0.9416 |
| clay earrings | 47 | 0.872 | 0.957 | 0.957 | 0.9032 | 0.9740 |
| cotton tote bag | 54 | 0.815 | 0.907 | 0.963 | 0.8675 | 0.9748 |
| embroidered pillow | 21 | 0.905 | 0.952 | 0.952 | 0.9312 | 0.9531 |
| glass pendant | 66 | 0.682 | 0.864 | 0.909 | 0.7765 | 0.9719 |
| handmade pottery | 54 | 0.907 | 1.000 | 1.000 | 0.9429 | 0.9932 |
| knit scarf | 66 | 0.758 | 0.848 | 0.879 | 0.7990 | 0.9466 |
| leather wallet | 31 | 0.742 | 0.968 | 0.968 | 0.8378 | 0.9669 |
| linen throw | 15 | 0.467 | 0.867 | 1.000 | 0.6280 | 0.8880 |
| macrame wall hanging | 47 | 0.851 | 0.979 | 0.979 | 0.9026 | 0.9866 |
| minimalist poster | 39 | 0.846 | 0.974 | 1.000 | 0.9046 | 0.9776 |
| soy candle | 28 | 0.429 | 0.500 | 0.571 | 0.4852 | 0.7154 |
| sterling silver ring | 18 | 1.000 | 1.000 | 1.000 | 1.0000 | 0.9913 |
| vintage brooch | 85 | 0.776 | 0.871 | 0.906 | 0.8187 | 0.9623 |
| wall art print | 63 | 0.746 | 0.937 | 0.968 | 0.8238 | 0.9757 |
| watercolor art | 65 | 0.892 | 0.923 | 0.938 | 0.9080 | 0.9726 |
| wooden spoon | 44 | 0.864 | 0.955 | 0.977 | 0.9133 | 0.9833 |
| woven basket | 54 | 0.889 | 0.944 | 0.981 | 0.9198 | 0.9710 |

On this holdout, Stage 4 edges Stage 3 on **R@1** (0.790 vs 0.766) and **MRR** (0.8346 vs 0.8187); **R@5** / **R@10** / **ROC-AUC** are similar.

---

## Ten × 1K extra Etsy holdouts (disjoint, balanced `keyword_seed`)

**Goal:** Ten additional evaluation sets of **1000 pairs** each, same schema as `etsy_image_pairs_holdout_1k`, with **`ETSY_BALANCED_KEYWORDS=1`** (soft round-robin across all `KEYWORD_SEEDS` in `build_dataset.py`) so labels stay spread across categories like the original holdout.

**Disjointness:** Each batch lives under `etsy_image_pairs_holdout_1k_batch01` … `etsy_image_pairs_holdout_1k_batch10`. While building, `ETSY_EXCLUDE_DATASET_DIR` is the union of `etsy_image_pairs/`, `etsy_image_pairs_holdout_1k/`, and every **prior** batch directory (comma-separated paths). No `listing_id` may appear in more than one of these sources.

**Commands:** `./scripts/holdout/build_holdout_10x1k_batches.sh` → `python3 scripts/holdout/verify_holdout_batches.py` → optional `./scripts/holdout/eval_holdout_batches.sh` (see Quick start above).

**Build / label spread** — refresh after datasets exist:

```bash
python3 scripts/holdout/verify_holdout_batches.py --print-summary
```

| Batch | Dataset directory | Rows | Keyword spread |
|-------|-------------------|------|----------------|
| 01 | `etsy_image_pairs_holdout_1k_batch01` | 1000 | 23 seeds · min 17 max 88 |
| 02 | `etsy_image_pairs_holdout_1k_batch02` | 1000 | 25 seeds · min 7 max 89 |
| 03 | `etsy_image_pairs_holdout_1k_batch03` | 1000 | 28 seeds · min 7 max 76 |
| 04 | `etsy_image_pairs_holdout_1k_batch04` | 1000 | 31 seeds · min 1 max 91 |
| 05 | `etsy_image_pairs_holdout_1k_batch05` | 1000 | 31 seeds · min 2 max 91 |
| 06 | `etsy_image_pairs_holdout_1k_batch06` | — | — |
| 07 | `etsy_image_pairs_holdout_1k_batch07` | — | — |
| 08 | `etsy_image_pairs_holdout_1k_batch08` | — | — |
| 09 | `etsy_image_pairs_holdout_1k_batch09` | — | — |
| 10 | `etsy_image_pairs_holdout_1k_batch10` | — | — |

### Overall retrieval (same metrics as holdout; paste from eval logs)

Example (edit checkpoint/config to match your run):

`python3 -m dinov2_finetune.evaluate --checkpoint models/stage4_hardneg/checkpoint.pt --config dinov2_finetune/configs/stage4_hardneg.yaml --dataset_path data/datasets/etsy_image_pairs_holdout_1k_batchNN --per_keyword`

Batches **01–05** below: `overall {…}` line from `logs/holdout_batch_evals/batchNN.log` (Stage 4 checkpoint `20260422_021232__stage4`; each run also includes `per_keyword {…}` in the same log).

| Batch | R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-------|-----|-----|------|-----|---------|
| 01 | 0.810 | 0.905 | 0.923 | 0.8522 | 0.9849 |
| 02 | 0.797 | 0.896 | 0.920 | 0.8428 | 0.9867 |
| 03 | 0.798 | 0.885 | 0.917 | 0.8385 | 0.9871 |
| 04 | 0.813 | 0.907 | 0.929 | 0.8544 | 0.9880 |
| 05 | 0.823 | 0.894 | 0.922 | 0.8574 | 0.9885 |


### Per `keyword_seed` (same table style as § Stage 3 — 1K fresh holdout)

For each batch, the evaluate run with `--per_keyword` emits the same breakdown as the original holdout section (overall table + per-seed rows). Keep one copy per batch in `logs/holdout_batch_evals/batchNN.log`, or paste selected batches here after `./scripts/holdout/eval_holdout_batches.sh`.

---

## Stage 6 — weak-category 5K fine-tune

**Run:** `20260427_110800__stage6` · **Dataset (train/val/test):** `etsy_image_pairs_weakcats_5k` — 5000 listing pairs, **22** `keyword_seeds` (see plan: small / low-texture / weak-cue categories), **disjoint** from `etsy_image_pairs`, `etsy_image_pairs_holdout_1k`, and `etsy_image_pairs_holdout_1k_batch01` … `batch10`. **Init:** `models/stage4_hardneg/checkpoint.pt` (Stage 4). **Head + LoRA** on Q/K/V (`lora_r=8`, `lora_alpha=16`); **within-keyword** hard negatives (`hard_negatives_k=2`, `same_keyword_mining: true`); `filter_keywords` = the 22 seeds; `mine_checkpoint` = same Stage 4 path.

**CLI overrides (this run; not the full defaults in `dinov2_finetune/configs/stage6_weakcats.yaml`):** `epochs=3`, `batch_size=16`, `max_steps_per_epoch=6`, `eval_batch_size=32` — see `run.jsonl` `event=start` for the exact config blob. Hard-negative **mining** still used all **4500** train rows before optimization.

**Comparability (test split):** The “Test” table below is the **weakcats 5K** held-out test split (5% of listings by `split_seed: 42`). It is **not** the same test set as Stages **0–4** in the “Held-out test — summary across stages” table (those use the main `etsy_image_pairs` test split). For apples-to-apples vs Stage 4, use **holdout 1K** and **batch09** in the extra-eval tables below.

**Per-epoch `keyword_seed` breakdowns** (holdout 1K, batch09): stored as JSON lines in `models/stage6_weakcats/run.jsonl` under each `event: "extra_eval"` (fields `per_keyword`).

### Validation (weakcats 5K — in-run val split)

| Epoch | train_loss | Val R@1 | Val R@5 | Val R@10 | Val MRR | Val ROC-AUC | wall_s |
|------:|-----------:|--------:|--------:|---------:|--------:|------------:|-------:|
| 0 | 0.7988 | 0.856 | 0.912 | 0.948 | 0.8860 | 0.9830 | 38.5 |
| 1 | 0.9649 | 0.856 | 0.912 | 0.948 | 0.8860 | 0.9831 | 1452.8 |
| 2 | 1.0871 | 0.856 | 0.912 | 0.948 | 0.8860 | 0.9831 | 1390.1 |

**Best val R@1:** 0.856 (flat across logged epochs; checkpoint chosen by best-val rule in `train.py`).

### Test (weakcats 5K test split, best val checkpoint)

| R@1 | R@5 | R@10 | MRR | ROC-AUC |
|-----|-----|------|-----|---------|
| 0.888 | 0.956 | 0.972 | 0.9208 | 0.9897 |

**Checkpoint:** `models/stage6_weakcats/checkpoint.pt` (same as `models/stage6_weakcats/checkpoint.pt`).

**Trainable params (logged):** 550656.

### Extra eval — `etsy_image_pairs_holdout_1k` (overall, same 1K as Stage 4 holdout section)

| Epoch | R@1 | R@5 | R@10 | MRR | ROC-AUC |
|------:|-----|-----|------|-----|---------|
| 0 | 0.789 | 0.887 | 0.908 | 0.8339 | 0.9872 |
| 1 | 0.789 | 0.886 | 0.908 | 0.8342 | 0.9872 |
| 2 | 0.787 | 0.887 | 0.908 | 0.8330 | 0.9873 |

**Reference (Stage 4 on same holdout, from this log):** R@1 **0.790** · R@5 0.886 · R@10 0.908 · MRR 0.8346 · ROC-AUC 0.9872. This Stage 6 run did **not** improve overall holdout R@1 vs that baseline.

### Extra eval — `etsy_image_pairs_holdout_1k_batch09` (overall)

| Epoch | R@1 | R@5 | R@10 | MRR | ROC-AUC |
|------:|-----|-----|------|-----|---------|
| 0 | 0.781 | 0.882 | 0.903 | 0.8267 | 0.9851 |
| 1 | 0.781 | 0.882 | 0.903 | 0.8265 | 0.9851 |
| 2 | 0.781 | 0.882 | 0.903 | 0.8267 | 0.9851 |

---

## Next step

Optional: rerun Stage 4 on hardware with more headroom using YAML `hard_negatives_k: 4` (and larger `batch_size`) to match the original recipe. For **Stage 6**, rerun **without** `max_steps_per_epoch` (or on GPU) to match `dinov2_finetune/configs/stage6_weakcats.yaml` and compare **holdout 1K** again.

---

*Source of truth: machine-readable logs are `models/<stage>/run.jsonl` (curated checkpoints) or `models/_runs/<timestamp>__<stage>/run.jsonl` (new runs).*
