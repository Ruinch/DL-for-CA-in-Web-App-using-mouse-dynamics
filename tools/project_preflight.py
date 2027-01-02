"""Read-only project diagnostics. Does not inspect Assignment folders or Git."""

from __future__ import annotations

import argparse
from importlib import metadata, util
import json
from pathlib import Path
import platform
import sys


PACKAGES = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn", "scipy": "scipy", "matplotlib": "matplotlib", "nbformat": "nbformat", "nbclient": "nbclient", "nbconvert": "nbconvert", "torch": "torch"}


def diagnose(root: Path, data: Path | None = None) -> dict:
    root = root.resolve(strict=True)
    if data is None and (root / 'data' / 'Mouse-Dynamics-Challenge-master').is_dir():
        data = root / 'data' / 'Mouse-Dynamics-Challenge-master'
    packages = {}
    for module, distribution in PACKAGES.items():
        available = util.find_spec(module) is not None
        try:
            version = metadata.version(distribution) if available else None
        except metadata.PackageNotFoundError:
            version = "unknown"
        packages[distribution] = {"available": available, "version": version}
    expected = ["research/baselines.py", "notebooks/Midterm_baselines.ipynb", "tests/smoke_test.py", "web-demo/index.html", "requirements.txt"]
    files = {name: (root / name).is_file() for name in expected}
    dataset = {"path": str(data.resolve()) if data else None, "verified": False}
    if data:
        # Structure is a preflight only: no labels, hashes or session counts are inferred.
        dataset["structure"] = {name: (data / name).exists() for name in ["training_files", "test_files", "public_labels.csv"]}
        dataset["verified"] = False
    blockers = []
    if not all(files.values()):
        blockers.append("Prior implementation is not fully restored; review archives before replacing code.")
    if not all(packages[k]["available"] for k in ["numpy", "pandas", "scikit-learn"]):
        blockers.append("Baseline dependencies are missing in this interpreter.")
    if not all(packages[k]["available"] for k in ["nbformat", "nbclient", "nbconvert"]):
        blockers.append("Notebook execution/export dependencies are missing in this interpreter.")
    if data is None or not all(dataset.get("structure", {}).values()):
        blockers.append("Balabit structure is not confirmed; supply a dataset root.")
    return {"schema_version": 1, "python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(), "project_root": str(root), "prior_implementation_files": files, "packages": packages, "dataset": dataset, "blockers": blockers, "ready_for_real_training": not blockers, "note": "Readiness describes prerequisites only. Verify recorded experiments using tools/verify_midterm.py."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    report = diagnose(args.root, args.data)
    print(json.dumps(report, indent=2))
    return 2 if report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
