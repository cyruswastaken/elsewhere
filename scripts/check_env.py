"""Check that the Elsewhere development environment is ready.

Run from the project root, inside the activated virtual environment:

    python scripts/check_env.py

It reports (it does not change anything):
  * Python version and whether we are inside the project's .venv
  * PyTorch version, CUDA availability, GPU name and VRAM
  * a tiny half-precision matrix multiply on the GPU (proves CUDA really works)
  * versions of the other required libraries
  * free disk space on the drive that holds the project

Exit code is 0 if everything required is present, 1 otherwise.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# (import name, pip package name) for every library in requirements.txt
REQUIRED_LIBS = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("PIL", "pillow"),
    ("open_clip", "open_clip_torch"),
    ("huggingface_hub", "huggingface_hub"),
    ("yaml", "pyyaml"),
    ("tensorboard", "tensorboard"),
    ("tqdm", "tqdm"),
    ("matplotlib", "matplotlib"),
    ("pytest", "pytest"),
    ("geopy", "geopy"),
]

# Our development subset needs roughly 16-18 GB; warn below this.
MIN_FREE_GB = 25


def section(title: str) -> None:
    print(f"\n=== {title} " + "=" * (60 - len(title)))


def check_python() -> bool:
    section("Python")
    print(f"Version     : {platform.python_version()} ({platform.architecture()[0]})")
    print(f"Executable  : {sys.executable}")
    in_venv = sys.prefix != sys.base_prefix
    print(f"In a venv   : {in_venv}")
    if not in_venv:
        print("WARNING: not running inside a virtual environment. Activate .venv first.")
    return True


def check_torch() -> bool:
    section("PyTorch / CUDA")
    try:
        import torch
    except ImportError:
        print("MISSING: torch is not installed (see README 'Setup').")
        return False

    print(f"torch       : {torch.__version__}")
    try:
        import torchvision

        print(f"torchvision : {torchvision.__version__}")
    except ImportError:
        print("MISSING: torchvision is not installed.")
        return False

    print(f"Built for CUDA : {torch.version.cuda}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available : {cuda_ok}")
    if not cuda_ok:
        if torch.version.cuda is None:
            print("This is a CPU-only build of PyTorch. Reinstall from the CUDA index (README).")
        else:
            print("CUDA build installed but no usable GPU found (driver issue?).")
        # Not fatal: the baseline can run on CPU, just slower.
        return True

    props = torch.cuda.get_device_properties(0)
    print(f"GPU            : {props.name}")
    print(f"VRAM           : {props.total_memory / 1024**3:.2f} GB")
    print(f"Compute cap.   : {props.major}.{props.minor}")
    print(f"cuDNN          : {torch.backends.cudnn.version()}")

    # Small fp16 matmul: confirms kernels actually run on this GPU.
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000 / 10
    print(f"fp16 2048x2048 matmul: {elapsed_ms:.2f} ms (GPU test passed)")
    return True


def check_libs() -> bool:
    section("Libraries")
    all_ok = True
    for import_name, pip_name in REQUIRED_LIBS:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"  ok       {pip_name:<18} {version}")
        except ImportError as exc:
            all_ok = False
            print(f"  MISSING  {pip_name:<18} ({exc})")
    return all_ok


def check_disk() -> bool:
    section("Disk")
    usage = shutil.disk_usage(PROJECT_ROOT)
    free_gb = usage.free / 1024**3
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Free space   : {free_gb:.1f} GB of {usage.total / 1024**3:.1f} GB")
    if free_gb < MIN_FREE_GB:
        print(f"WARNING: less than {MIN_FREE_GB} GB free; the dev subset needs ~16-18 GB.")
    return True


def main() -> int:
    print("Elsewhere environment check")
    results = [check_python(), check_torch(), check_libs(), check_disk()]
    section("Summary")
    if all(results):
        print("All required components found.")
        return 0
    print("Some required components are missing - see messages above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
