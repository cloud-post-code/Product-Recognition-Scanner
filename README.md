# Workspace map

Two independent areas live here: **Etsy image-pair datasets + DINOv2 fine-tuning** (this root, `dinov2_finetune/`, `data/`, `results/`, `scripts/`), and **`Barcodeless/`** (a separate app).

**On-disk layout (canonical):**

| Area | Path | Contents |
|------|------|----------|
| **Data** | `data/datasets/` | Hugging Face `etsy_image_pairs*` dataset folders (Arrow + metadata) |
| **Data exports** | `data/exports/` | `etsy_image_pairs.csv`, `etsy_image_pairs.json` |
| **Scripts** | `scripts/` | `build_dataset.py`, `holdout/`, `eval/` |
| **Results** | `results/` | `EXPERIMENTS.md`, `runs/`, `holdout_batch_evals/`, `logs/` |
| **Weights** | `results/runs/<run_id>/checkpoint.pt` | One checkpoint per training run |
| **Code** | `dinov2_finetune/` | Training, eval, configs (`configs/*.yaml`) |

**Compatibility symlinks at repo root** (so existing YAML and commands like `dataset_path: "etsy_image_pairs"` keep working):

- `etsy_image_pairs` → `data/datasets/etsy_image_pairs`, and the same pattern for each `etsy_image_pairs_holdout_*` folder
- `etsy_image_pairs.csv` / `.json` → `data/exports/…`
- `build_dataset.py` → `scripts/build_dataset.py`
- `dinov2_finetune/runs` → `../results/runs`
- `dinov2_finetune/holdout_batch_evals` → `../results/holdout_batch_evals`
- `dinov2_finetune/EXPERIMENTS.md` → `../results/EXPERIMENTS.md`

---

## Data

| What | Canonical path | Root shortcut |
|------|----------------|---------------|
| Main training dataset | `data/datasets/etsy_image_pairs/` | `etsy_image_pairs/` |
| 1K holdout | `data/datasets/etsy_image_pairs_holdout_1k/` | `etsy_image_pairs_holdout_1k/` |
| Ten extra 1K holdouts | `data/datasets/etsy_image_pairs_holdout_1k_batchNN/` | same name at root |
| All holdouts merged (11K) | `data/datasets/etsy_image_pairs_holdout_all_11k/` | `etsy_image_pairs_holdout_all_11k/` (run `./merge_all_holdouts.sh` after 1K + batches exist) |
| Tabular exports | `data/exports/etsy_image_pairs.csv` (and `.json`) | symlinks at root |

Builder: from repo root, `python3 build_dataset.py` (see `scripts/build_dataset.py` header). Default output is `data/datasets/etsy_image_pairs`.

---

## Scripts

| What | Where |
|------|--------|
| Holdout build / verify / eval | `scripts/holdout/` |
| Etsy dataset builder | `scripts/build_dataset.py` (also `build_dataset.py` at root) |
| Eval utilities | `scripts/eval/` |
| Root shortcuts | `build_holdout_*.sh`, `eval_holdout_*.sh`, `merge_all_holdouts.sh`, `verify_holdout_*.py` → `scripts/holdout/` |

```bash
./scripts/holdout/build_holdout_1k.sh
python3 scripts/holdout/verify_holdout_1k.py
./scripts/holdout/eval_holdout_1k.sh
```

---

## Results and weights

| What | Where |
|------|--------|
| Experiment log (tables, narrative) | `results/EXPERIMENTS.md` (also openable as `dinov2_finetune/EXPERIMENTS.md`) |
| Per-run JSONL, plots, `checkpoint.pt` | `results/runs/<timestamp>__<stage>/` (YAML may say `dinov2_finetune/runs/...`; same files via symlink) |
| Holdout batch eval logs | `results/holdout_batch_evals/` |
| Ad hoc logs | `results/logs/` |

---

## Code (DINOv2)

| What | Where |
|------|--------|
| Package | `dinov2_finetune/*.py` |
| Configs | `dinov2_finetune/configs/` |
| How-to | `dinov2_finetune/README.md` |

---

## Other

| What | Where |
|------|--------|
| Python deps | `requirements.txt` |
| Separate product | `Barcodeless/` |
| Editor notes | `.cursor/` |

---

## Quick links

- Training and eval: `dinov2_finetune/README.md`
- Metrics log: `results/EXPERIMENTS.md`
