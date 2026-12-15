"""Check submission completeness and hashes without installing ML packages."""

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dlc.artifacts import inspect_run, proof_matches, read_json, resolve_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    try:
        run = resolve_run(args.run)
        result = inspect_run(run)
        proof = run / "reproduction/verification.json"
        if not proof.is_file() or not proof_matches(run, read_json(proof)):
            result["problems"].append("Missing or outdated saved-model reproduction verification.")
    except (OSError, ValueError, KeyError) as error:
        result = {"ready": False, "problems": [str(error)]}
    for relative in ("README.md", "requirements.txt", "config/requirements-review.txt",
                     "docs/REPRODUCIBILITY.md", "notebooks/Assignment1_Review.ipynb",
                     "examples/flows.csv", "examples/flows_expected.csv"):
        if not (ROOT / relative).is_file():
            result["problems"].append(f"Missing project file: {relative}")
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        if any(part in {".venv", "data", "results", "review", "__pycache__"} for part in relative.parts):
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(relative))
        except (OSError, SyntaxError) as error:
            result["problems"].append(str(error))
    candidates = [p for p in (ROOT / "artifacts").rglob("*") if p.is_file()
                  and "__pycache__" not in p.parts]
    for path in candidates:
        if path.stat().st_size > 50 * 1024 * 1024:
            result["problems"].append(f"File exceeds the project's 50 MiB limit: {path.relative_to(ROOT)}")
    try:
        ignored = subprocess.run(["git", "check-ignore", "--stdin"], cwd=ROOT,
            input="\n".join(p.relative_to(ROOT).as_posix() for p in candidates) + "\n",
            text=True, capture_output=True)
        if ignored.returncode == 0:
            result["problems"].append("Required artifacts are ignored by Git: " + ignored.stdout.strip())
        elif ignored.returncode not in (1, 128):
            result["problems"].append("Could not check Git ignore rules: " + ignored.stderr.strip())
    except FileNotFoundError:
        pass  # ZIP recipients do not need Git installed to verify the bundle.
    result["ready"] = not result["problems"]
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ready"] else 1)


if __name__ == "__main__":
    main()
