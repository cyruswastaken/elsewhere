# Experiment log

All numbers come from runs on the development subset (90k train / 10k val / 50k test; see `docs/data_exploration.md`). Nothing here is copied from the paper unless it says so.

---

## E0 — Geocell resolution and its error floor (2026-12-20)

`scripts/build_geocells.py` fits a quadtree on the train coordinates only.

The **oracle** row assumes the classifier always picks the correct cell and predicts that cell's centroid. No classifier using these cells can do better, so it is the cost of discretising the world.

| Cells (max / min per cell) | Classes | Median imgs/class | Oracle val median km | Oracle val acc@25km | Oracle test median km | Oracle test acc@25km |
|---|---|---|---|---|---|---|
| q500_30 | 411 | 200 | 80.2 | 9.7% | 328.1 | 1.4% |
| q250_20 | 825 | 95 | 49.0 | 22.2% | 227.5 | 3.1% |
| q100_10 | 2,034 | 38.5 | 27.2 | 46.6% | 152.0 | 7.3% |

**Reading it:**
- **Finer cells lower the floor but leave fewer examples per class**, so each class is harder to learn. This is the core trade-off of classification-based geolocation. We train heads on several resolutions and let validation decide.
- **The test floor is much higher than the validation floor.** Test images lie mostly in regions where our training data is sparse, so cells there are huge. Even a perfect cell classifier would have a median test error of 152–328 km. Retrieval (k-NN) has no such floor, since it can predict the exact coordinates of a training image. That is one reason to compare both approaches.

---

## Phase 2 setup (applies to E1–E6)

- **Features:** frozen CLIP ViT-B/32 (LAION-2B) or ResNet-50 (ImageNet) embeddings, computed once (`scripts/extract_embeddings.py`). The GPU (RTX 3050 4 GB) processed ~330–360 images/s in batches.
- **Model selection:** always on **validation median km**. The test set (shard 00, 50k images) was evaluated only for the runs listed under "Test results", after selection.
- **Reproducing:** each run has its config in `experiments/<run>/config.yaml` and a matching `configs/*.yaml`. `python scripts/summarize_experiments.py [--split test]` regenerates the tables below.

## E1 — Floors: no image information (2026-12-20)

| Run | Val median km | Val country | Test median km | Test country |
|---|---|---|---|---|
| floor_top_cell (always the most populated cell: Kuwait) | 5,303 | 0.3% | 6,211 | 0.0% |
| floor_medoid (always the geographic median of train: NL) | 5,823 | 1.1% | 7,193 | 0.1% |

The most populated q250 cell is a single spot in Kuwait with more than 250 images. That is a data quirk: one location photographed many times.

## E2 — Retrieval (k-NN), Approach C (2026-12-20)

Cosine similarity against all 90k train embeddings, exact search on GPU (~0.03–0.14 ms per query).

| Run | Val median km | Val ≤25 km | Val country |
|---|---|---|---|
| knn_clip k1 (nearest neighbour) | 653 | 12.7% | 51.1% |
| knn_clip k20 vote r100 | 518 | 12.5% | 55.5% |
| knn_clip k50 vote r250 (best val) | 478 | 8.0% | 55.9% |
| knn_resnet50 k20 vote r100 | 1,739 | 6.8% | 36.1% |
| knn_resnet50 k1 | 2,083 | 6.9% | 32.9% |

- **CLIP beats ResNet-50 by a wide margin** with the same method, as in the paper (D2).
- Voting over several neighbours helps the median on validation. On **test** it did not: k=1 gave 2,163 km and the vote 2,345 km. Validation does not predict test well here (see E6).

## E3 — Geocell classifier, Approach B (2026-12-20)

**Linear probe** (one linear layer, 30 epochs, ~15–45 s per run):

| Run | Val median km | Val ≤25 km | Val country |
|---|---|---|---|
| clip q100_10 linear | 372 | 12.2% | 59.6% |
| clip q250_20 linear | 376 | 7.4% | 59.3% |
| clip q500_30 linear | 410 | 3.6% | 57.6% |
| resnet50 q500_30 linear | 1,183 | 2.2% | 41.0% |
| resnet50 q250_20 linear | 1,260 | 4.0% | 41.3% |
| resnet50 q100_10 linear | 1,319 | 5.8% | 39.7% |

- With CLIP, finer cells do better: a lower error floor (E0) outweighs having fewer examples per class.
- ResNet-50 does best at epochs 6–8, then validation error rises. Its 2,048 features overfit 90k images quickly.

**Improving the head** (CLIP, q100_10 unless noted; MLP = 1 hidden layer of 1024, dropout 0.3, weight decay 0.05):

| Run | Val median km | Val ≤25 km | Val country | Val GeoScore |
|---|---|---|---|---|
| linear | 372 | 12.2% | 59.6% | 3,219 |
| MLP | 340 | 12.7% | 61.1% | 3,296 |
| MLP + label smoothing 0.1 | 343 | 12.6% | 60.4% | 3,258 |
| MLP + geo soft labels τ=150 km | 280 | 11.8% | 63.1% | 3,375 |
| MLP + geo soft labels τ=75 km | 261 | 12.7% | 64.1% | 3,404 |
| MLP + geo soft labels τ=25 km | 259 | 13.8% | 64.0% | 3,424 |
| **MLP + geo soft labels τ=40 km** | **252** | 13.3% | **64.3%** | **3,432** |
| MLP (q250_20) + geo τ=75 km | 276 | 7.8% | 63.4% | 3,390 |

**Geographic soft labels were the biggest single gain** (340 → 252 km median).
- Plain cross-entropy treats "predicted the neighbouring cell" as just as wrong as "predicted another continent".
- With soft labels, the training target spreads probability over cells by distance from the true location, `exp(-d / τ)`. The model is rewarded for being close, not only for being exactly right.
- Ordinary label smoothing spreads probability uniformly instead, and it did not help.

## E4 — Hybrid: classify, then retrieve, Approach D (2026-12-20)

Score each of the top-k retrieved training images by `log P(its cell) + similarity / T` and return the best one's coordinates (`ml/models/hybrid.py`).

| Run (head = MLP geo τ=40) | Val median km | Val ≤25 km | Val country | Val GeoScore |
|---|---|---|---|---|
| head alone | 252 | 13.3% | 64.3% | 3,432 |
| hybrid k20 T0.05 | 266 | 18.6% | 64.3% | 3,431 |
| hybrid k50 T0.05 | 251 | 19.0% | 65.2% | 3,469 |
| **hybrid k100 T0.05** | **243** | **19.1%** | **65.3%** | **3,475** |

- The hybrid adds little at country level.
- It adds a lot at **street and city level**: ≤25 km goes from 13.3% to 19.1%, and ≤1 km from 0.1% to 0.9%. The classifier alone can never be closer than a cell centroid; retrieval can return a nearby real photo.

## Test results (evaluated once, after selection on validation)

| Run | Median km | Mean km | ≤1 km | ≤25 km | ≤100 km | ≤250 km | ≤750 km | Country | GeoScore |
|---|---|---|---|---|---|---|---|---|---|
| **hybrid (MLP geo40 + k100 retrieval)** | **1,147** | **3,509** | 0.0% | **5.5%** | **15.7%** | **26.1%** | **43.0%** | **45.2%** | **2,314** |
| clip_q100_10_mlp_geo40 | 1,166 | 3,562 | 0.0% | 1.7% | 11.3% | 24.1% | 42.3% | 43.9% | 2,265 |
| clip_q100_10_mlp_geo40_bal05 (E5) | 1,149 | 3,519 | – | 1.7% | – | – | 42.6% | 42.4% | 2,275 |
| clip_q100_10_linear | 1,461 | 3,876 | 0.0% | 1.5% | 9.2% | 20.3% | 37.7% | 39.7% | 2,078 |
| knn_clip k1 | 2,163 | 4,475 | 0.0% | 4.8% | 11.8% | 18.5% | 31.5% | 34.8% | 1,831 |
| knn_clip k50 vote r250 | 2,345 | 4,546 | 0.0% | 1.8% | 6.2% | 15.2% | 28.7% | 31.9% | 1,705 |
| resnet50_q500_30_linear | 4,269 | 5,639 | 0.0% | 0.2% | 2.4% | 8.4% | 20.6% | 23.7% | 1,298 |
| knn_resnet50 k20 vote | 5,845 | 6,162 | 0.0% | 2.5% | 6.9% | 10.7% | 18.5% | 22.7% | 1,170 |
| floor_top_cell | 6,211 | 7,429 | 0.0% | 0.0% | 0.0% | 0.0% | 0.7% | 0.0% | 320 |
| floor_medoid | 7,193 | 7,054 | 0.0% | 0.0% | 0.0% | 0.2% | 2.1% | 0.1% | 415 |

**Inference cost:** batched backbone ~2.8 ms/image on the GPU (~360 img/s); classifier head 0.19 ms/image (batch of 1); hybrid retrieval and scoring ~0.03–0.05 ms/image (batched). End-to-end latency for a single uploaded image will be measured in Phase 5.

**Context, not a like-for-like comparison:** the OSV-5M paper's ViT-B-32 (LAION) row reports 35.7% country accuracy and 2,992 km mean error. That model was trained on the full 4.9M images and evaluated on all 210k test images, with a different training setup. We use 90k training images and 50k test images (shard 00).

## E5 — Country-balanced training (2026-12-20)

This tries to counter the US/Europe skew (D8) by down-weighting images from common countries, using weight ∝ (1 / country count)^β.

| Run | Val median km | Val country | Val macro country acc | Val macro median km |
|---|---|---|---|---|
| β = 0 (geo40) | 252 | 64.3% | 35.6% | 1,985 |
| β = 0.5 | 308 | 60.3% | 37.2% | 1,815 |
| β = 1.0 | 535 | 47.0% | 38.4% | 1,577 |

- On validation, balancing trades overall accuracy for accuracy averaged per country ("macro").
- Validation looks like train, so it cannot show whether this helps under the test distribution. We therefore ran **one pre-declared test ablation for β = 0.5**: test median 1,149 km (vs 1,166 km), country 42.4% (vs 43.9%). That is roughly neutral.
- **Conclusion: re-weighting the training data does not fix the test gap.** E6 shows why.

## E6 — Error analysis (2026-12-20, `notebooks/02_error_analysis.ipynb`)

**1. Training-data coverage explains most of the val→test gap.** For each image we measured the distance to the nearest training image:

| Nearest train image | Val share | Val median error | Test share | Test median error |
|---|---|---|---|---|
| < 1 km | 29.8% | 190 km | 1.5% | 504 km |
| 1–10 km | 58.1% | 227 km | 28.5% | 498 km |
| 10–50 km | 11.3% | 412 km | 38.4% | 856 km |
| 50–200 km | 0.6% | 1,296 km | 23.6% | 2,172 km |
| 200–1,000 km | 0.1% | 1,725 km | 7.8% | 4,032 km |

- 88% of validation images have a training image within 10 km. Only 30% of test images do.
- Error rises steeply as the nearest training image gets further away. The most direct fix is **more training data in sparse regions**, meaning more shards.

![Error vs density](figures/error_vs_train_density.png)

**2. Photographer shortcut (the main finding).**
- The most confident failures (top-1 probability ~0.97–0.99, errors of 6,000–17,000 km) are mostly dashcam images with the car's bonnet or a mount visible. The model seems to recognise the camera and vehicle, i.e. the photographer, rather than the place.
- We checked this with numbers (hybrid model):

| Split | Images whose photographer is in train | Median km: seen / unseen photographer | Country acc: seen / unseen | Chosen neighbour taken by the same photographer |
|---|---|---|---|---|
| val | 96.8% | 227 / 880 | 66.2% / 37.9% | 44.5% |
| test | 90.1% | 948 / 3,596 | 48.3% / 17.4% | 30.9% |

- **On photographers it has never seen, the model is far worse** (17.4% country accuracy on test).
- Part of what it "knows" is *which photographer* took a photo and where they usually drive. This shortcut also inflates validation, where 96.8% of photographers also appear in train.
- **Implication:** our numbers overstate how well it will do on arbitrary user uploads. See D13.

**3. Confidence is meaningful.** Test error falls steadily as the classifier's top-1 probability rises (Spearman ρ = −0.27):

| Top-1 probability | Test share | Test median km | Test country acc |
|---|---|---|---|
| ≤ 0.05 | 8.0% | 2,257 | 24.2% |
| 0.05–0.1 | 18.1% | 2,012 | 34.8% |
| 0.1–0.2 | 26.6% | 1,578 | 41.2% |
| 0.2–0.3 | 15.1% | 1,183 | 46.3% |
| 0.3–0.5 | 16.3% | 779 | 52.1% |
| > 0.5 | 15.9% | 271 | 66.4% |

The app can show this probability as a confidence indicator, with bands described in words (low / medium / high). It must not be presented as a calibrated probability: the shortcut cases above are very confident and very wrong.

**4. Typical confusions** are neighbours or look-alikes: Canada↔US (609 + 316 images), Russia→US/Sweden/Finland, Mexico/Argentina/Kazakhstan→US, DR Congo→Zambia/Uganda. Many errors fall back to the US, the most common training country.

![Test error map](figures/test_error_map.png)

---

# Phase 3

## Setup changes (D14–D16)

| | Phase 2 (`osv5m_subset`) | Phase 3 (`osv5m_subset_v2`) |
|---|---|---|
| Train-pool shards | 00–01 (100k) | 00–05 (300k) |
| Train / val | 90k / 10k | 270k / 30k |
| Validation grouped by | capture sequence | **photographer** (no photographer appears in both train and val) |
| Test | shard 00, 50k images | unchanged |

**Validation numbers from the two phases are not comparable.** v2 validation contains only photographers the model has never seen, so it is much harder. That is the intended effect.

## E7 — More data: lower error floor (2026-12-20)

| Cells (v2) | Classes | Median imgs/class | Oracle val median | Oracle test median | Oracle test ≤25 km |
|---|---|---|---|---|---|
| q300_30 | 2,056 | 115 | 38.8 km | 157.0 km | 7.4% |
| q150_15 | 4,063 | 58 | 26.1 km | 110.2 km | 13.2% |
| q100_10 | 6,071 | 39 | 21.1 km | 89.7 km | 17.5% |

The Phase 2 q100_10 cells had a test oracle median of 152 km. With 3× the data, the floor of the finest cells drops to 90 km.

## E8 — Phase 2 recipe on v2, and bottom-cropping (2026-12-20)

All results are on v2 validation (photographers unseen). The head is an MLP with geo soft labels, τ = 40 km.

| Run | Features | Val median km | Val ≤25 km | Val country | Val GeoScore |
|---|---|---|---|---|---|
| floor_medoid | – | 2,611 | – | 0.4% | – |
| knn k1 | CLIP | 1,172 | 2.0% | 31.9% | 2,124 |
| knn k20 vote | CLIP | 988 | 2.8% | 36.8% | 2,323 |
| knn k20 vote | CLIP top-75% | 1,159 | 2.3% | 33.5% | 2,152 |
| head q300_30 | CLIP | **753** | 3.4% | 41.5% | 2,601 |
| head q150_15 | CLIP | 770 | 3.6% | 41.8% | 2,596 |
| head q100_10 | CLIP | 757 | 3.8% | 42.7% | 2,611 |
| head q300_30 | CLIP top-75% | 858 | 3.0% | 38.7% | 2,471 |
| head q150_15 | CLIP top-75% | 879 | 3.4% | 39.0% | 2,448 |
| head q100_10 | CLIP top-75% | 882 | 3.5% | 39.3% | 2,454 |
| hybrid q300_30 + k100 | CLIP | 735 | 4.2% | 42.6% | 2,631 |
| hybrid q100_10 + k100 | CLIP | **726** | **4.4%** | **43.7%** | **2,657** |

**Findings:**
- **Bottom-cropping hurts every method** (by 100–170 km median), even on photographers the model has never seen. The bottom quarter of a street-level frame holds real geographic signal: road surface, lane markings, kerbs. Removing it costs more than it gains against the car-bonnet shortcut. Fine-tuning therefore uses full frames (`crop_top: 1.0`) and relies on random crops and colour jitter instead.
- Cell resolution matters little here; all three are within 17 km of each other. By the selection rule (validation median), q300_30 is chosen for fine-tuning. It is also the cheapest, with 2k classes.
- Retrieval refinement still helps: 753 → 735 km with q300, and 726 km with q100.

## E9 — Fine-tuning CLIP's last block (2026-12-20)

**Setup:**
- Config: `configs/v2_ft_clip_q300_30.yaml`.
- Unfrozen: block 12 of 12, `ln_post` and `proj` (10.1M trainable parameters); the head is warm-started from `v2_clip_q300_30_mlp_geo40`.
- Training: 3 passes over 270k images at batch 128, AdamW, OneCycle with LR 1e-5 for the backbone and 1e-4 for the head, geo soft labels τ = 40 km, AMP.
- Augmentation: full frame, RandomResizedCrop (scale 0.5–1), colour jitter, no flip.
- Cost: 65 min on an RTX 3050 Laptop, peak 1.26 GB VRAM, ~256 img/s.

| Epoch | Val median | Val country |
|---|---|---|
| 0 (frozen start) | 753 km | 41.5% |
| 1 | 754 km | 42.2% |
| 2 | 756 km | 42.1% |
| 3 (kept) | **745 km** | **42.8%** |

Re-extracting all 350k images with the fine-tuned encoder (backbone `ft_v2_ft_clip_q300_30`) improves every method that uses its features:

| Run (v2 val) | Frozen CLIP | Fine-tuned CLIP |
|---|---|---|
| knn k20 vote | 988 km / 36.8% | 946 km / 37.9% |
| MLP head q100_10 | 757 km / 42.7% | 727 km / 44.1% |
| hybrid (q300 head) k100 | 735 km / 42.6% | 731 km / 43.8% |
| hybrid (q100 head) k100 | 726 km / 43.7% | **712 km / 44.8%** |

**Findings:**
- The gain is real but small, about 2–4% on the median. It came in the last pass, as the learning rate annealed.
- More data (E7–E8) mattered far more than fine-tuning.
- Fine-tuning improves the *features* themselves, not only the head: retrieval, which uses no head, also improves (988 → 946 km).

**Engineering notes (Windows):**
- The first two full runs crashed: pinned memory gave "CUDA error: resource already mapped", and 12 persistent loader workers hit the paging-file commit limit (error 1455).
- Fixed by turning off `pin_memory`, making the workers non-persistent and using 4 workers.
- Throughput was unchanged; the GPU is the bottleneck.

## E10 — Phase 3 test evaluation (2026-12-20)

Models were selected on v2 validation and evaluated on test **once**, with `scripts/evaluate_test.py`.
- "Seen" / "unseen" means the test photographer does / does not appear in *that model's* training split.
- The Phase 2 model trained on fewer photographers, so its unseen share is smaller (9.9% vs 17.0%).

| Model | Test median | ≤25 km | ≤750 km | Country | GeoScore | Seen: median / country | Unseen: median / country |
|---|---|---|---|---|---|---|---|
| Phase 2 hybrid `clip_q100_10_mlp_geo40` k100 | 1,147 km | 5.5% | 43.0% | 45.3% | 2,314 | 948 km / 48.3% | 3,583 km / 17.4% |
| v2 head `v2_clip_q300_30_mlp_geo40` | 862 km | 2.2% | 47.6% | 48.0% | 2,466 | 655 km / 52.3% | 2,419 km / 26.9% |
| v2 hybrid `v2_clip_q100_10_mlp_geo40` k100 | 766 km | 9.6% | 49.7% | 51.8% | 2,603 | 540 km / 56.7% | 2,463 km / 28.1% |
| **v2 fine-tuned hybrid `v2_ftfeat_q100_10_mlp_geo40` k100** | **690 km** | **10.5%** | **51.2%** | **53.2%** | **2,669** | 468 km / 58.2% | 2,428 km / 28.7% |

**Findings:**
- Phase 3 cut the test median by 40% (1,147 → 690 km) and nearly doubled ≤25 km hits (5.5% → 10.5%).
- Most of the gain on *unseen* photographers came from more data plus photographer-grouped validation (17% → 28% country).
- Fine-tuning helped seen photographers more (540 → 468 km) than unseen ones (2,463 → 2,428 km). The model is still learning some photographer-specific cues, and generalising to new photographers remains the main open problem.
- The validation (712 km) and test (690 km) medians are now close. Photographer-grouped validation predicts test performance much better than Phase 2's sequence-grouped split did (243 km val vs 1,147 km test).
