# Elsewhere

**Visual geolocation from a single photograph.** Elsewhere looks at a street-level photo and estimates where on Earth it was taken. It returns coordinates, country and region, several candidate locations and a confidence for each.

> Status: **Phase 2 complete (baselines trained and evaluated).** Next: Phase 3 (model improvement).

---

## Results so far

These are test results on 50,000 held-out OSV-5M images (test shard 00). The models were trained on 90,000 images and chosen on a separate validation split. Full log: [docs/experiments.md](docs/experiments.md).

| Model | Median error | ≤25 km | ≤750 km | Country |
|---|---|---|---|---|
| Fixed guess (no image) | 6,211 km | 0.0% | 0.7% | 0.0% |
| ResNet-50 (ImageNet) + linear geocell classifier | 4,269 km | 0.2% | 20.6% | 23.7% |
| CLIP + nearest-neighbour retrieval | 2,163 km | 4.8% | 31.5% | 34.8% |
| CLIP + linear geocell classifier | 1,461 km | 1.5% | 37.7% | 39.7% |
| CLIP + MLP classifier with geographic soft labels | 1,166 km | 1.7% | 42.3% | 43.9% |
| **CLIP + classifier + retrieval refinement (hybrid)** | **1,147 km** | **5.5%** | **43.0%** | **45.2%** |

**Key findings:**
- **CLIP features carry far more location information than ImageNet ResNet-50 features.**
- **Distance-aware (soft) training targets** were the biggest single improvement.
- **Retrieval refinement** turns region-level guesses into city-level hits: ≤25 km accuracy roughly triples, from 1.7% to 5.5%.
- **The gap between validation and test comes mostly from training-data coverage.** Errors grow steeply when no training image is nearby.
- **Limitation:** the model partly recognises *photographers* (dashcam, car bonnet) rather than places. On test images from photographers not seen in training, country accuracy is only 17.4%.

![Error vs training-data density](docs/figures/error_vs_train_density.png)

## How it works

1. A pretrained **CLIP ViT-B/32** image encoder turns each photo into a 512-number embedding. The encoder stays frozen, so this is transfer learning with no full training run.
2. The world is divided into **adaptive geocells** with a quadtree, which uses smaller cells where training photos are dense. A small classifier predicts which cell a photo belongs to.
3. A second method, **k-nearest-neighbour retrieval**, finds the most similar training photos and uses their known coordinates.
4. Both are scored by **great-circle (Haversine) error in kilometres** on a held-out test set.

The reasoning behind these choices is in [docs/decisions.md](docs/decisions.md).

## Dataset

[OpenStreetView-5M](https://osv5m.github.io/) (Astruc et al., CVPR 2024) is 4.9M geotagged Mapillary street-view images from 225 countries. It is hosted on Hugging Face as [`osv5m/osv5m`](https://huggingface.co/datasets/osv5m/osv5m) and licensed **CC-BY-SA 4.0**.

The full dataset is about 259 GB. This project downloads only a small subset: a few of the 98 training archives plus one test archive. Images are never committed to this repository.

## Setup (Windows PowerShell)

Requirements: Python 3.12+ and Git. An NVIDIA GPU is optional but recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch with CUDA from PyTorch's own index. Use the selector at <https://pytorch.org/get-started/locally/> (Windows, Pip, Python, latest CUDA) to get the exact command. It looks like this:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining dependencies and run the environment check:

```powershell
pip install -r requirements.txt
python scripts/check_env.py
```

## Getting the data

Download only the development subset (~9.6 GB: metadata CSVs, train shards 00–01, test shard 00):

```powershell
python scripts/download_subset.py --dry-run   # shows files, sizes and disk check
python scripts/download_subset.py
```

Files land in `data/raw/osv5m/`, and each zip is extracted to `images/<split>/<NN>/` and then deleted. Re-running the script skips anything already done.

Then build the processed subset and run the tests:

```powershell
python scripts/build_subset.py   # train/val/test Parquet + manifest in data/processed/osv5m_subset/
python -m pytest
```

The validation set is 10% of the training images, chosen by whole capture sequences (seed 42). This gives 90,000 train, 10,000 val and 50,000 test images. No sequence is shared between any two splits.

## Reproducing the Phase 2 results

All training runs on cached embeddings, so after the one-time extraction (~15 min on an RTX 3050) every experiment takes seconds to a minute.

```powershell
python scripts/build_geocells.py --max-per-cell 100 --min-per-cell 10
python scripts/extract_embeddings.py --backbone clip_vitb32
python scripts/run_floors.py
python scripts/run_knn.py --backbone clip_vitb32 --k 1
python scripts/train_head.py --config configs/clip_q100_10_mlp_geo40.yaml
python scripts/run_hybrid.py --head clip_q100_10_mlp_geo40 --k 100
python scripts/summarize_experiments.py
```

Add `--split test` (or `--eval-test` for `train_head.py`) only for final evaluations. TensorBoard curves: `tensorboard --logdir runs`.

## Data at a glance

The development subset has 100k train and 50k test images. Full details are in [docs/data_exploration.md](docs/data_exploration.md).

![Train vs test coverage](docs/figures/subset_world_map.png)

- The US holds 25% of train images, and the top 10 countries hold 58%.
- The test set is spread far more evenly across the world: 28% of test images are in the southern hemisphere, against 12.5% of train.
- No capture sequence appears in both train and test.

## Project layout

```
app/          Web application (FastAPI backend, templates, static assets)  [Phase 5]
ml/
  geo/        Haversine distance, geocells, coordinate utilities
  features/   Embedding extraction and cache
  datasets/   Dataset loading over the OSV-5M subset
  models/     Prediction heads and retrieval index
  training/   Training loops
  evaluation/ Geographic metrics
  inference/  Single-image prediction
configs/      YAML experiment configs (one file per run)
data/         raw/ processed/ samples/  (git-ignored)
experiments/  Per-run configs and metrics (checkpoints git-ignored)
notebooks/    Exploration notebooks
scripts/      Command-line utilities (download, subset building, checks)
tests/        Pytest test suite
docs/         Design decisions and experiment log
```

## Responsible use

Predictions are **statistical estimates, not verified locations**. Elsewhere is trained on public street-level imagery. It is not designed to locate people or private residences, and it must not be used for that. The web app will not store uploaded photographs.

## Acknowledgements

- Dataset: OpenStreetView-5M, built on [Mapillary](https://www.mapillary.com/) imagery (CC-BY-SA 4.0).
- CLIP weights via [OpenCLIP](https://github.com/mlfoundations/open_clip).
