# Elsewhere

**Visual geolocation from a single photograph.** Elsewhere looks at a street-level photo and estimates where on Earth it was taken. It returns coordinates, country and region, several candidate locations and a confidence for each.

> Status: **Phase 1 complete (environment, data subset, exploration). Next: Phase 2 — baseline model.** No model has been trained yet. Results will appear here only once experiments have actually produced them.

---

## How it works (planned baseline)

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
