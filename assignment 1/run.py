"""Run experiment stages from the assignment folder. Use --help for the available commands."""

import argparse
from datetime import datetime, timezone
import os

# Set before importing numerical libraries or initializing CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

def prepare():
    from dlc.common import ROOT, environment, load_json, save_json, settings, sha256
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
    import shutil
    for path in code + [ROOT / "requirements.txt", ROOT / "config" / "config.json"]:
        destination = output / "source" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    # A root-level config also makes the historical snapshot easy to inspect.
    shutil.copy2(ROOT / "config" / "config.json", output / "source" / "config.json")
    save_json(output / "prepared.json", {
        "array_sha256": {name: sha256(output / f"{name}.npz") for name in parts},
        "code_sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in code},
    })
    save_json(ROOT / "results" / "current.json", {"run_id": run_id})
    print("Prepared", run_id, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["download", "prepare", "logistic", "tree", "mlp", "ablation", "evaluate", "all", "review-data", "verify", "predict"])
    parser.add_argument("--run", help="Submitted run directory; defaults to artifacts/current.json.")
    parser.add_argument("--download", action="store_true", help="Download the pinned CSV archive before rebuilding review inputs.")
    parser.add_argument("--raw-dir", help="Original CSV directory for review-data.")
    parser.add_argument("--input", help="Flow-feature CSV for predict.")
    parser.add_argument("--output", help="Prediction CSV or verification output directory.")
    parser.add_argument("--model", choices=["logistic", "tree", "mlp"], default="logistic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage == "verify":
        from dlc.review import verify
        verify(args.run, args.output)
        return
    if args.stage == "predict":
        if not args.input:
            parser.error("predict requires --input.")
        from dlc.review import predict_csv
        predict_csv(args.input, args.output or "review/predictions.csv", args.model, args.seed, args.run)
        return
    if args.stage == "review-data":
        from dlc.artifacts import resolve_run
        if args.download:
            from dlc.download import download_dataset
            download_dataset()
        from dlc.replay import rebuild_inputs
        rebuild_inputs(resolve_run(args.run), args.raw_dir)
        return
    from dlc.common import run_directory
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
