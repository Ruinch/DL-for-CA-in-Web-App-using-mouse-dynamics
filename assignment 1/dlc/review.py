"""Evaluate submitted fitted models on saved inputs without retraining."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .artifacts import MODELS, ROOT, digest, inspect_run, read_json, resolve_run
from .metrics import classification_metrics, select_threshold
from .models.mlp import FlowMLP, predict as mlp_predict
from .preprocessing import feature_frame


def load_model(run, name, seed):
    directory = run / name / f"seed_{seed}"
    if name != "mlp":
        model = joblib.load(directory / "model.joblib")
        return lambda matrix: model.predict_proba(matrix)[:, 1]
    config = read_json(run / "config.json")
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model = FlowMLP(checkpoint["input_features"], config["mlp_width"], config["mlp_dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return lambda matrix: mlp_predict(model, matrix)


def arrays(run, split):
    with np.load(run / f"{split}.npz", allow_pickle=False) as archive:
        return archive["x"], archive["y"]


def verify(run=None, output=None):
    run = resolve_run(run)
    status = inspect_run(run)
    if not status["ready"]:
        raise ValueError("Incomplete or changed review bundle:\n" + "\n".join(status["problems"]))
    config = read_json(run / "config.json")
    output = Path(output) if output else ROOT / "review" / run.name
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["cpu_threads"])
    validation_x, validation_y = arrays(run, "validation")
    test_x, test_y = arrays(run, "test")
    metadata = pd.read_csv(run / "review_metadata.csv.gz")
    test_meta = metadata.loc[metadata["split"].eq("test")].reset_index(drop=True)
    validation_meta = metadata.loc[metadata["split"].eq("validation")].reset_index(drop=True)
    for target, meta in ((test_y, test_meta), (validation_y, validation_meta)):
        np.testing.assert_array_equal(target, meta["_label"].ne("BENIGN").astype(int).to_numpy())
    rates = test_meta["Flow Packets/s"].to_numpy()
    high = np.isfinite(rates) & (rates > read_json(run / "preprocessing.json")["high_rate_threshold"])
    slices = {"full_test": np.ones(len(test_y), dtype=bool), "high_rate": high,
              "ordinary_rate": np.isfinite(rates) & ~high}
    recorded = pd.read_csv(run / "metrics_by_seed.csv")
    checks, metrics, problems = [], [], []
    with threadpool_limits(limits=config["cpu_threads"]):
        for name in MODELS:
            for seed in config["seeds"]:
                directory = run / name / f"seed_{seed}"
                details = read_json(directory / "complete.json")
                predict = load_model(run, name, seed)
                validation_scores, test_scores = predict(validation_x), predict(test_x)
                with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
                    max_difference = max(float(np.max(np.abs(test_scores - saved["test"]))),
                                         float(np.max(np.abs(validation_scores - saved["validation"]))))
                    scores_match = bool(np.allclose(test_scores, saved["test"], atol=1e-5, rtol=1e-5)
                                        and np.allclose(validation_scores, saved["validation"], atol=1e-5, rtol=1e-5))
                    mismatches = int(np.sum((test_scores >= details["threshold"]) !=
                                            (saved["test"] >= details["threshold"])))
                selected = select_threshold(validation_y, validation_scores, config["target_fpr"])
                threshold_matches = bool(np.isclose(selected, details["threshold"], atol=1e-6, rtol=1e-6))
                check = {"model": name, "seed": seed, "scores_match": scores_match,
                         "maximum_score_difference": max_difference,
                         "test_decision_mismatches": mismatches,
                         "validation_threshold_matches": threshold_matches}
                checks.append(check)
                if not scores_match or mismatches or not threshold_matches:
                    problems.append(f"Saved-model reproduction differs for {name}, seed {seed}: {check}")
                for slice_name, mask in slices.items():
                    result = classification_metrics(test_y[mask], test_scores[mask], details["threshold"])
                    result.update(model=name, seed=seed, slice=slice_name)
                    metrics.append(result)
                    reference = recorded.loc[recorded.model.eq(name) & recorded.seed.eq(seed)
                                             & recorded["slice"].eq(slice_name)]
                    if len(reference) != 1:
                        problems.append(f"Missing or repeated reference metrics: {name}/{seed}/{slice_name}")
                        continue
                    reference = reference.iloc[0]
                    for metric in ("tn", "fp", "fn", "tp", "rows", "attacks", "ap", "precision", "recall", "fpr", "macro_f1", "weighted_f1"):
                        actual, expected = result[metric], reference[metric]
                        equal = (actual is None and pd.isna(expected)) or (
                            actual is not None and not pd.isna(expected)
                            and bool(np.isclose(actual, expected, atol=1e-5, rtol=1e-5)))
                        if not equal:
                            problems.append(f"Metric differs: {name}/{seed}/{slice_name}/{metric}: {actual} vs {expected}")
                print("Verified saved model", name, "seed", seed, "max score difference", max_difference, flush=True)
    pd.DataFrame(checks).to_csv(output / "checkpoint_checks.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "recomputed_metrics.csv", index=False)
    evidence = ["config.json", "preprocessor.joblib", "preprocessing.json",
                "validation.npz", "test.npz", "review_metadata.csv.gz", "metrics_by_seed.csv"]
    for name in MODELS:
        for seed in config["seeds"]:
            prefix = f"{name}/seed_{seed}"
            evidence.extend(f"{prefix}/{filename}" for filename in ("complete.json", "predictions.npz",
                            "best.pt" if name == "mlp" else "model.joblib"))
    result = {"verified": not problems, "run_id": run.name, "models_checked": len(checks),
              "inference_device": "cpu", "score_atol": 1e-5, "score_rtol": 1e-5,
              "retrained": False, "verified_input_hashes": {name: digest(run / name) for name in evidence},
              "problems": problems}
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if problems:
        raise ValueError("Saved-model verification failed. Inspect " + str(output / "verification.json"))
    return result


def predict_csv(input_path, output_path, name="logistic", seed=42, run=None):
    run = resolve_run(run)
    status = inspect_run(run)
    if not status["ready"]:
        raise ValueError("Artifact integrity check failed: " + "; ".join(status["problems"]))
    config = read_json(run / "config.json")
    if seed not in config["seeds"]:
        raise ValueError("Seed is not present in the submitted run.")
    frame = pd.read_csv(input_path)
    frame.columns = frame.columns.str.strip()
    saved = joblib.load(run / "preprocessor.joblib")
    required = [column for column in saved["features"] if not column.startswith("protocol_")]
    missing = set(required + ["Protocol"]) - set(frame.columns)
    if missing:
        raise ValueError("Input CSV lacks flow features: " + ", ".join(sorted(missing)))
    numeric = frame[required].apply(pd.to_numeric, errors="coerce")
    numeric["_protocol"] = pd.to_numeric(frame["Protocol"], errors="coerce")
    matrix = saved["pipeline"].transform(feature_frame(numeric)[saved["features"]]).astype("float32")
    torch.set_num_threads(config["cpu_threads"])
    with threadpool_limits(limits=config["cpu_threads"]):
        scores = load_model(run, name, seed)(matrix)
    threshold = read_json(run / name / f"seed_{seed}" / "complete.json")["threshold"]
    result = pd.DataFrame({"input_row": np.arange(len(frame)), "model": name, "seed": seed,
                           "score": scores, "threshold": threshold,
                           "decision": np.where(scores >= threshold, "ATTACK", "BENIGN")})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print("Saved", len(result), "predictions to", output_path, flush=True)
    return result
