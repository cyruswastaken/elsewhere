# Data exploration — OSV-5M development subset

Source: [notebooks/01_explore_subset.ipynb](../notebooks/01_explore_subset.ipynb), run on 2026-12-19. Every number below comes from that notebook's output, except the top-5 country counts and the test-sequence statistics in section 5, which came from a one-off check run the same day.

Subset: train shards `00`–`01` and test shard `00`.

## 1. Completeness
- **100,000 / 100,000** train images and **50,000 / 50,000** test images have a metadata row. Nothing is orphaned.
- Coordinates are all valid. None are out of range, none sit at (0, 0), and no two images share identical coordinates.
- **Missing values** (train / test):
  - `sub-region` 32.4% / 53.3%. It is unreliable as a label, so we won't use it as a target.
  - `road_index` 2.4% / 8.0%
  - `region` 0.5% / 0.8%
  - `city` and `creator_id` are effectively complete.

## 2. Images
- In a sample of 2,000 train images, all are RGB and 1,998 are exactly **512 px tall**.
- Widths run from 511 to 1,504 px, with a mean of 800 px. Most are ~682 px (4:3) or ~906–910 px (16:9).
- So every model input needs a resize or crop to a square (224×224 for CLIP), and wide images lose their edges when cropped.

## 3. Countries: strong imbalance
- The train subset covers **200** countries and the test subset **217**. **23 test countries (435 images)** do not appear in our train subset at all, so the model cannot learn them from this subset.
- The train subset is very concentrated. The **US alone holds 25.0%**, the top 5 countries 44.3%, the top 10 58.4% and the top 20 72.5%.
- Top 5 countries, by image count:
  - train: US 25,032 · DE 5,555 · FR 4,910 · RU 4,551 · JP 4,290
  - test: US 5,689 · RU 3,622 · AU 2,630 · BR 2,427 · CA 2,303

![Top countries](figures/subset_top_countries.png)

## 4. Train and test have different geographic distributions
- The two splits are not drawn the same way:
  - **Train** mirrors where Mapillary users upload: dense in the US, Western Europe and Japan.
  - **Test** is spread far more evenly along the world's road network. The paper says it was curated to follow real population density.
- Examples of the gap:
  - Germany: 5.6% of train but 0.6% of test.
  - Canada: 1.8% of train but 4.6% of test.
  - India: 1.0% of train but 3.0% of test.
  - Southern hemisphere: **12.5%** of train against **28.0%** of test.

![World map](figures/subset_world_map.png)

**Implication:**
- A validation set carved out of train will look like train, not like test. Validation scores will likely be **more optimistic** than test scores.
- A model that leans on its "prior" (guessing Europe or the US when unsure) is punished on test.
- We will report validation and test separately, and later try countering the imbalance, for example by weighting countries during training.

## 5. Sequences and creators (leakage)
- **Train:** 100,000 images come from 91,691 sequences and 6,963 creators.
  - Sequences are small: median 1, max 6 images.
  - But **15.6%** of train images share a sequence with another train image.
  - The top 10 creators contribute 23.1% of train images.
- **Train vs test:**
  - **0 sequences** are shared, which is consistent with the official split.
  - **2,512 creators** appear in both. The official protocol therefore separates by sequence and distance, not by photographer.
- **Test (one-off check):** 50,000 images come from 32,484 sequences, and 52.7% of test images share a sequence with another test image (max 25). This contradicts our earlier reading that the test set keeps only one image per sequence. Either that statement applies to a different stage of the dataset's construction, or we misread it. Either way, it does not affect leakage between train and test.

**Implication for the validation split:**
- Group by `sequence`, matching the official train/test protocol, so near-duplicate frames never cross between train and validation.
- Grouping by creator would be stricter. But the official test set shares creators with train, so creator-level grouping would make validation harder than the real benchmark.

## 6. Capture dates
- `captured_at` is a Unix timestamp in milliseconds.
- Train images were taken between **2011 and 2022**, with a median year of 2018.

## 7. Processed subset (`scripts/build_subset.py`, seed 42)

| Split | Images | Sequences | Creators | Countries |
|---|---|---|---|---|
| train | 90,000 | 82,491 | 6,687 | 198 |
| val | 10,000 | 9,200 | 2,316 | 164 |
| test | 50,000 | 32,484 | 3,484 | 217 |

- The leakage checks found 0 shared image IDs and 0 shared sequences between every pair of splits.
- Two countries (KM, NC) ended up only in validation, because all their images fall in sequences assigned to val.
- The split is grouped by sequence only. Images from neighbouring sequences on the same road can still be less than 1 km apart across train and val. The official test set rules this out with a 1 km buffer, which is one more reason validation scores will be optimistic. Adding a spatial buffer to validation is a possible later refinement.

