"""Small helpers for files, configuration and reproducibility."""

import hashlib
import json
import os
import platform
import random
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def settings():
    return load_json(ROOT / "config" / "config.json")


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def environment():
    import torch

    names = ["numpy", "pandas", "scikit-learn", "torch", "matplotlib", "joblib", "threadpoolctl"]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "packages": {name: version(name) for name in names},
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def run_directory():
    pointer = ROOT / "results" / "current.json"
    if not pointer.exists():
        raise RuntimeError("Run the prepare stage first.")
    return ROOT / "results" / load_json(pointer)["run_id"]
