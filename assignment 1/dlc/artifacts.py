"""Standard-library integrity checks for a saved, reviewable experiment."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("logistic", "tree", "mlp")
FIGURES = ("class_support", "precision_recall", "confusion_matrices",
           "learning_curves", "threshold_selection", "shift_comparison")
BASE_FILES = (
    "config.json", "environment.json", "prepared.json", "source.json",
    "data_audit.json", "split_audit.json", "split_manifest.csv.gz",
    "preprocessing.json", "preprocessor.joblib", "feature_decisions.csv",
    "class_distributions.csv", "benchmark_summary.csv", "metrics_by_seed.csv",
    "subtype_detection.csv", "timing_ablation.json", "shift_definition.json",
    "report.md", "error_analysis.md", "error_cases.csv", "error_case_features.csv",
    "evaluation_complete.json",
)
REVIEW_FILES = ("validation.npz", "test.npz", "review_metadata.csv.gz")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def resolve_run(path=None):
    if path is not None:
        candidate = Path(path)
        return (candidate if candidate.is_absolute() else ROOT / candidate).resolve()
    pointer = ROOT / "artifacts" / "current.json"
    if not pointer.exists():
        raise FileNotFoundError("No submitted run. See docs/REPRODUCIBILITY.md.")
    run_id = read_json(pointer)["run_id"]
    candidate = (ROOT / "artifacts" / "runs" / run_id).resolve()
    if candidate.parent != (ROOT / "artifacts" / "runs").resolve():
        raise ValueError("Invalid run identifier in artifacts/current.json.")
    return candidate


def required_files(run, include_inputs=True):
    names = list(BASE_FILES)
    config = read_json(run / "config.json")
    seeds = config.get("seeds", [])
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("A submitted run needs at least three distinct seeds.")
    for model in MODELS:
        names.extend(f"{model}/{name}.json" for name in ("selection", "tuning"))
        for seed in seeds:
            prefix = f"{model}/seed_{seed}"
            names.extend(f"{prefix}/{name}" for name in ("complete.json", "predictions.npz"))
            names.append(f"{prefix}/" + ("best.pt" if model == "mlp" else "model.joblib"))
            if model == "mlp":
                names.append(f"{prefix}/learning_curve.csv")
    names.extend(f"figures/{name}.png" for name in FIGURES)
    if include_inputs:
        names.extend(REVIEW_FILES)
    prepared = read_json(run / "prepared.json")
    names.extend("source/" + name for name in prepared["code_sha256"])
    names.extend(("source/config.json", "source/requirements.txt"))
    return names


def inspect_run(run, include_inputs=True, require_manifest=True):
    run = Path(run).resolve()
    problems = []
    try:
        required = required_files(run, include_inputs)
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {"ready": False, "run_id": run.name, "problems": [str(error)]}
    for name in required:
        if not (run / name).is_file():
            problems.append(f"Missing {name}")
    prepared = read_json(run / "prepared.json")
    for name, expected in prepared["code_sha256"].items():
        path = (run / "source" / name).resolve()
        if not path.is_relative_to(run / "source"):
            problems.append(f"Invalid recorded source path: {name}")
        elif path.is_file() and digest(path) != expected:
            problems.append(f"Recorded source hash differs: {name}")
    if (run / "evaluation_complete.json").is_file():
        complete = read_json(run / "evaluation_complete.json")
        if not complete.get("meets_three_error_case_requirement"):
            problems.append("The saved evaluation does not contain three observed error cases.")
    manifest_path = run / "artifact_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        actual = {p.relative_to(run).as_posix() for p in run.rglob("*")
                  if p.is_file() and p.name != "artifact_manifest.json"
                  and "__pycache__" not in p.parts}
        recorded = set(manifest["files"])
        if actual != recorded:
            problems.append("Artifact manifest file list differs from the bundle contents.")
        for name, details in manifest["files"].items():
            path = (run / name).resolve()
            if not path.is_relative_to(run):
                problems.append(f"Invalid artifact path: {name}")
            elif not path.is_file():
                problems.append(f"Manifest file is missing: {name}")
            elif path.stat().st_size != details["bytes"] or digest(path) != details["sha256"]:
                problems.append(f"Artifact integrity check failed: {name}")
    elif require_manifest:
        problems.append("Missing artifact_manifest.json; run scripts/prepare_submission.py.")
    return {"ready": not problems, "run_id": run.name,
            "required_files": len(required), "problems": problems}


def write_manifest(run):
    run = Path(run)
    records = {}
    for path in sorted(run.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json" or "__pycache__" in path.parts:
            continue
        records[path.relative_to(run).as_posix()] = {
            "bytes": path.stat().st_size, "sha256": digest(path)}
    manifest = {"format_version": 1, "run_id": run.name,
                "created_utc": datetime.now(timezone.utc).isoformat(), "files": records}
    (run / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def proof_matches(run, proof):
    """A verification record is valid only for the exact evaluated inputs."""
    run = Path(run).resolve()
    seeds = read_json(run / "config.json")["seeds"]
    evidence = {"config.json", "preprocessor.joblib", "preprocessing.json",
                "validation.npz", "test.npz", "review_metadata.csv.gz", "metrics_by_seed.csv"}
    for model in MODELS:
        for seed in seeds:
            prefix = f"{model}/seed_{seed}"
            evidence.update(f"{prefix}/{name}" for name in ("complete.json", "predictions.npz",
                            "best.pt" if model == "mlp" else "model.joblib"))
    hashes = proof.get("verified_input_hashes", {})
    return (proof.get("verified") is True and proof.get("retrained") is False
            and proof.get("run_id") == run.name
            and proof.get("models_checked") == len(MODELS) * len(seeds)
            and not proof.get("problems") and set(hashes) == evidence
            and all((run / name).is_file() and digest(run / name) == expected
                    for name, expected in hashes.items()))
