"""Run stages from assignment1. Use --help for the available commands."""

import argparse
from datetime import datetime, timezone
import os

# Set before importing numerical libraries or initializing CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from dlc.common import ROOT, environment, load_json, run_directory, save_json, settings, sha256


def prepare():
    from dlc.data import read_and_audit
    from dlc.preprocessing import prepare_arrays
    from dlc.split import split_flows

    config = settings()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "results" / run_id
    output.mkdir(parents=True)
    save_json(output / "config.json", config)
    save_json(output / "environment.json", environment())
    frame, audit = read_and_audit(ROOT / "data" / "raw", output, config)
    parts = split_flows(frame, output, config)
    prepare_arrays(parts, audit, output, config)
    source = ROOT / "data" / "raw" / "source.json"
    if source.exists():
        save_json(output / "source.json", load_json(source))
    code = list((ROOT / "dlc").rglob("*.py")) + [ROOT / "run.py"]
    save_json(output / "prepared.json", {
        "array_sha256": {name: sha256(output / f"{name}.npz") for name in parts},
        "code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in code},
    })
    save_json(ROOT / "results" / "current.json", {"run_id": run_id})
    print("Prepared", run_id, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["download", "prepare", "logistic", "tree", "mlp", "ablation", "evaluate", "all"])
    args = parser.parse_args()
    if args.stage in ["download", "all"]:
        from dlc.download import download_dataset
        download_dataset()
    if args.stage in ["prepare", "all"]:
        prepare()
    if args.stage in ["logistic", "tree", "mlp", "all"]:
        from dlc.training import train_model
        names = ["logistic", "tree", "mlp"] if args.stage == "all" else [args.stage]
        for name in names:
            train_model(name, run_directory())
    if args.stage in ["ablation", "all"]:
        from dlc.training import timing_ablation
        timing_ablation(run_directory())
    if args.stage in ["evaluate", "all"]:
        from dlc.evaluation import evaluate
        evaluate(run_directory())


if __name__ == "__main__":
    main()
