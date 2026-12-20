# Design decisions

A running log of the main technical decisions, each with its reasoning. New entries go at the bottom.

---

### D1 — Use a subset of OSV-5M, downloaded selectively (2026-12-19)
- **Context:** The full dataset is about 259 GB: 98 training zips of ~2.5 GB each and 5 test zips totalling 9.4 GB. The laptop has about 63 GB free.
- **Decision:** Download `train.csv` and `test.csv`, 2 training shards (~100k images) and test shard `00` (~50k images) with `hf_hub_download`. Never use `snapshot_download`, which fetches everything.
- **Why:** A subset of about 16–18 GB fits on disk and is enough to compare methods. We can add more shards later if results stop improving with the data we have.

### D2 — Frozen CLIP ViT-B/32 embeddings as the baseline backbone (2026-12-19)
- **Decision:** Embed each image once with a pretrained, frozen CLIP ViT-B/32 and cache the vectors. ResNet-50 (ImageNet) goes through the same pipeline as a comparison.
- **Why:**
  - CLIP learned from web image–text pairs that often name places, so its features carry geographic information. In the OSV-5M paper (Table 2), ViT-B/32 CLIP reached 35.7% country accuracy against 20.8% for ImageNet ResNet-50.
  - Caching the embeddings means training runs on 512-d vectors, which takes minutes and fits the 4 GB VRAM GPU.

### D3 — Geocell classification before coordinate regression (2026-12-19)
- **Decision:** Treat geolocation as classification over adaptive quadtree geocells. Direct lat/lon regression comes later, as an ablation.
- **Why:**
  - A photo can look plausible in several distant places. Regression trained with a squared-error loss averages those places into one point between them, often in the ocean.
  - Classification keeps the alternatives apart. Its top-k cells give us candidate locations and its softmax probabilities give us confidence.
  - A quadtree adapts cell size to data density. Fixed grids leave cells empty in sparse regions and overloaded in Europe and the US.

### D4 — Validation split grouped by capture sequence (2026-12-19)
- **Decision:** Hold out a validation set from the training subset, splitting by Mapillary `sequence`. The official test shard is used only for milestone evaluations, never for tuning.
- **Why:** Frames from one sequence are near-duplicates. A random split would leak them across train and validation and inflate the scores.

### D5 — FastAPI for the backend (2026-12-19)
- **Why:** It validates uploads through typed request models, generates API docs automatically, and can serve the HTML/JS frontend itself. It is used in Phase 5.

### D6 — Extract shard zips once, then delete them (2026-12-19)
- **Decision:** `scripts/download_subset.py` extracts each zip into its own folder, refusing entries whose paths would escape that folder ("zip slip"). It then deletes the zip unless `--keep-zip` is given.
- **Why:**
  - Loose JPEGs are simpler to inspect in notebooks and to load with PIL than reading from inside a zip, which is awkward with multi-process data loading on Windows.
  - Deleting the zips avoids keeping two copies (~7 GB).
  - We only read every image once, during embedding extraction, so the overhead of many small files on NTFS is acceptable.

### D7 — Notebooks are committed with their executed outputs (2026-12-19)
- **Decision:** Notebooks are run headlessly with `nbclient` and committed with their outputs and figures. Key figures are also saved to `docs/figures/`.
- **Why:** The outputs render on GitHub, so a reader can check every statistic without the 10 GB dataset. Because the notebook is always executed before committing, the outputs match its code.

### D8 — Report validation and test separately because their distributions differ (2026-12-19)
- **Finding:** The train subset is US/Europe-heavy (US 25%, southern hemisphere 12.5%). The official test set is spread far more evenly (US 11.4%, southern hemisphere 28%). See docs/data_exploration.md.
- **Decision:**
  - Keep the sequence-grouped validation split for tuning.
  - Always report test metrics alongside validation metrics, and expect test to be worse.
  - Country-balanced training is a Phase 3 candidate.

### D9 — Our own quadtree cells; predict the cell's training-image centroid (2026-12-20)
- **Decision:**
  - Build the cells ourselves from the 90k training coordinates. We don't use the dataset's precomputed `quadtree_*` columns.
  - When a cell is predicted, return the spherical mean of that cell's training images.
  - Return the cell's most common country as the country prediction.
- **Why:**
  - Our own cells match the data we actually train on and are easy to explain.
  - The centroid is where the photos actually are (roads, towns). A cell's box centre can be in the sea.
  - Taking the country from the cell needs no external reverse-geocoding service.
- **Resolution:** to be chosen on validation, from q500_30 / q250_20 / q100_10 (see docs/experiments.md, E0).

### D10 — Embeddings cached as float16 (2026-12-20)
- **Decision:** Store backbone outputs as float16 `.npy` arrays, with an ids array stored alongside to check alignment.
- **Why:** Half the disk and RAM of float32. The precision lost (~3 significant digits) is far below what matters for similarity search or a linear head.


### D11 — Phase 2 model: MLP head with geographic soft labels + retrieval refinement (2026-12-20)
- **Decision:** The reference model is the hybrid:
  - CLIP ViT-B/32 features
  - q100_10 geocells
  - MLP head trained on geo soft labels with τ = 40 km
  - re-ranking of the top 100 retrieved training images
- **Why:**
  - Best validation median (243 km) and best test results of everything we tried: 1,147 km median, 45.2% country, 5.5% within 25 km.
  - It covers every output the app needs: top-k cells → candidate regions; the classifier's probability → confidence; the chosen neighbour → precise coordinates.
- See docs/experiments.md, E3–E4.

### D12 — Geographic soft labels instead of one-hot targets (2026-12-20)
- **Decision:** Each training target spreads probability over cells in proportion to `exp(-distance / τ)` from the true location.
- **Why:**
  - One-hot cross-entropy treats a neighbouring cell as just as wrong as another continent.
  - Distance-aware targets cut the validation median from 340 to 252 km.
  - Uniform label smoothing gave no gain.

### D13 — Known limitation: photographer shortcut (2026-12-20)
- **Finding:** On test, accuracy is far higher when the photographer also appears in training: 48.3% vs 17.4% country accuracy. Most confident failures show a car bonnet or camera mount. The model partly identifies *who* took the photo (camera, vehicle) rather than *where*.
- **Consequences:**
  1. Validation and test numbers overstate performance on photos from new people, which is exactly the app's use case. The README and app must say so.
  2. Candidate fixes for Phase 3:
     - a validation split grouped by photographer, for honest model selection
     - cropping the bottom of dashcam frames
     - augmentations that hide the vehicle
     - partially fine-tuning the backbone, so it learns scene content rather than camera identity
