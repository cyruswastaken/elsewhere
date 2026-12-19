"""Download a small, reproducible subset of OpenStreetView-5M from Hugging Face.

The full dataset is ~259 GB (98 train zips + 5 test zips). This script fetches
only the files we ask for, one by one, with `hf_hub_download`:

  * train.csv and test.csv          (metadata for ALL images, ~3 GB together)
  * images/train/NN.zip             (chosen train shards, ~2.5 GB / ~50k images each)
  * images/test/NN.zip              (chosen test shards, ~2.25 GB / ~50k images each)

Each zip is then extracted into its own folder, e.g.
    data/raw/osv5m/images/train/00/
and (by default) deleted afterwards to save disk space.

Usage (from the project root, venv active):

    python scripts/download_subset.py --dry-run          # show plan + sizes only
    python scripts/download_subset.py                    # defaults: train 00 01, test 00
    python scripts/download_subset.py --train-shards 0 1 2 --test-shards 0
    python scripts/download_subset.py --keep-zip         # keep zips after extraction

Re-running is safe: finished downloads and extractions are skipped.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

# Must be set before huggingface_hub is imported.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from tqdm import tqdm  # noqa: E402

REPO_ID = "osv5m/osv5m"
REPO_TYPE = "dataset"
METADATA_FILES = ["train.csv", "test.csv"]
NUM_TRAIN_SHARDS = 98  # images/train/00.zip .. 97.zip
NUM_TEST_SHARDS = 5    # images/test/00.zip .. 04.zip

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw" / "osv5m"
DONE_MARKER = ".extracted"  # written inside a shard folder once extraction finished


def shard_path(split: str, index: int) -> str:
    """Repository path of a shard, e.g. ('train', 3) -> 'images/train/03.zip'."""
    return f"images/{split}/{index:02d}.zip"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-shards", type=int, nargs="*", default=[0, 1],
                   help="Train shard indices to download (0-97). Default: 0 1")
    p.add_argument("--test-shards", type=int, nargs="*", default=[0],
                   help="Test shard indices to download (0-4). Default: 0")
    p.add_argument("--skip-metadata", action="store_true", help="Do not download train.csv / test.csv")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Destination folder")
    p.add_argument("--keep-zip", action="store_true", help="Keep zip files after extracting them")
    p.add_argument("--dry-run", action="store_true", help="Print the plan and sizes, download nothing")
    args = p.parse_args()

    for i in args.train_shards:
        if not 0 <= i < NUM_TRAIN_SHARDS:
            p.error(f"train shard {i} out of range 0-{NUM_TRAIN_SHARDS - 1}")
    for i in args.test_shards:
        if not 0 <= i < NUM_TEST_SHARDS:
            p.error(f"test shard {i} out of range 0-{NUM_TEST_SHARDS - 1}")
    return args


def remote_sizes(paths: list[str]) -> dict[str, int]:
    """Ask the Hugging Face API for the size (bytes) of each file, without downloading."""
    info = HfApi().get_paths_info(REPO_ID, paths, repo_type=REPO_TYPE)
    return {item.path: getattr(item, "size", 0) or 0 for item in info}


def is_already_extracted(shard_dir: Path) -> bool:
    return (shard_dir / DONE_MARKER).exists()


def safe_extract(zip_file: Path, dest: Path) -> int:
    """Extract a zip into `dest`, refusing any entry that would escape `dest`.

    Downloaded archives are untrusted input: a crafted entry name such as
    '../../evil.py' ("zip slip") could otherwise write outside the target folder.
    Returns the number of files extracted.
    """
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_file) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        for member in tqdm(members, desc=f"extract {zip_file.name}", unit="file"):
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise RuntimeError(f"Unsafe path in archive, aborting: {member.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    return count


def download(repo_path: str, out_dir: Path) -> Path:
    """Download one file into out_dir, mirroring the repository layout.

    hf_hub_download skips files that are already complete in local_dir.
    """
    local = hf_hub_download(repo_id=REPO_ID, filename=repo_path, repo_type=REPO_TYPE, local_dir=out_dir)
    return Path(local)


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir.resolve()

    metadata = [] if args.skip_metadata else METADATA_FILES
    shards = [("train", i) for i in args.train_shards] + [("test", i) for i in args.test_shards]
    shard_repo_paths = [shard_path(s, i) for s, i in shards]

    # Skip shards that were already downloaded AND extracted in an earlier run.
    pending_shards = [
        (s, i, p) for (s, i), p in zip(shards, shard_repo_paths)
        if not is_already_extracted(out_dir / "images" / s / f"{i:02d}")
    ]
    pending_metadata = [m for m in metadata if not (out_dir / m).exists()]
    to_download = pending_metadata + [p for _, _, p in pending_shards]

    print(f"Repository : {REPO_ID} ({REPO_TYPE})")
    print(f"Destination: {out_dir}")

    if not to_download:
        print("Everything requested is already present. Nothing to do.")
        return 0

    sizes = remote_sizes(to_download)
    total = sum(sizes.values())
    print("\nFiles to download:")
    for path in to_download:
        print(f"  {path:<24} {sizes.get(path, 0) / 1024**3:6.2f} GB")
    print(f"  {'TOTAL':<24} {total / 1024**3:6.2f} GB")

    # Zips are extracted next to themselves, so peak usage is about one extra
    # zip's worth when --keep-zip is off, and double the zips when it is on.
    largest_zip = max((sizes.get(p, 0) for _, _, p in pending_shards), default=0)
    zip_total = sum(sizes.get(p, 0) for _, _, p in pending_shards)
    needed = total + (zip_total if args.keep_zip else largest_zip)
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    print(f"\nEstimated peak disk use: {needed / 1024**3:.2f} GB   Free: {free / 1024**3:.2f} GB")
    if needed > free * 0.9:
        print("ERROR: not enough free disk space for this plan.")
        return 1

    if args.dry_run:
        print("\nDry run: nothing downloaded.")
        return 0

    start = time.perf_counter()

    for name in pending_metadata:
        print(f"\nDownloading {name} ...")
        download(name, out_dir)

    for split, index, repo_path in pending_shards:
        print(f"\nDownloading {repo_path} ...")
        zip_file = download(repo_path, out_dir)
        shard_dir = out_dir / "images" / split / f"{index:02d}"
        n = safe_extract(zip_file, shard_dir)
        (shard_dir / DONE_MARKER).write_text(f"{n}\n", encoding="utf-8")
        print(f"Extracted {n} files into {shard_dir}")
        if not args.keep_zip:
            zip_file.unlink()
            print(f"Deleted {zip_file.name} to save space")

    minutes = (time.perf_counter() - start) / 60
    print(f"\nDone in {minutes:.1f} min.")
    print(f"Free disk space now: {shutil.disk_usage(out_dir).free / 1024**3:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
