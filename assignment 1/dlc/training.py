"""Validation-only model selection followed by three fixed-seed final runs."""

import importlib
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch

from .common import load_json, save_json, settings, sha256
from .metrics import classification_metrics, cpu_latency, select_threshold
from .models import mlp


def load_arrays(run):
    manifest = load_json(run / "prepared.json")
    if settings() != load_json(run / "config.json"):
        raise ValueError("config/config.json changed after preparation. Prepare a new run before training.")
    from .common import ROOT
    for relative, expected in manifest["code_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Code changed after preparation: {relative}. Prepare a new run.")
    arrays = {}
    for name in ["train", "validation", "test"]:
        path = run / f"{name}.npz"
        if sha256(path) != manifest["array_sha256"][name]:
            raise ValueError(f"Prepared array changed: {name}.")
        with np.load(path) as saved:
            arrays[name] = (saved["x"], saved["y"])
    return arrays


def train_one(name, parameters, seed, config, arrays, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if name == "mlp":
        model, details = mlp.train(parameters, seed, config, arrays["train"], arrays["validation"], directory)
        predict = lambda matrix: mlp.predict(model, matrix)
    else:
        module = importlib.import_module(f"dlc.models.{name}")
        model = module.build(parameters, seed, config)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(*arrays["train"])
        details = {"train_seconds": time.perf_counter() - started,
                   "training_device": "cpu", "trainable_parameters": None,
                   "warnings": [str(item.message) for item in caught]}
        if any(issubclass(item.category, ConvergenceWarning) for item in caught):
            save_json(directory / "fit_problem.json", details)
            raise RuntimeError("Logistic regression did not converge. Inspect fit_problem.json and the preprocessing before reporting it.")
        joblib.dump(model, directory / "model.joblib")
        predict = lambda matrix: model.predict_proba(matrix)[:, 1]
    return model, predict, details


def train_model(name, run):
    config = load_json(run / "config.json")
    torch.set_num_threads(config["cpu_threads"])
    arrays = load_arrays(run)
    module = importlib.import_module(f"dlc.models.{name}")
    directory = run / name
    directory.mkdir(exist_ok=True)
    with threadpool_limits(limits=config["cpu_threads"]):
        tuning = []
        started = time.perf_counter()
        for index, parameters in enumerate(module.candidates(config)):
            candidate_directory = directory / "tuning" / f"candidate_{index}"
            print(name, "candidate", index, parameters, flush=True)
            _, predict, details = train_one(name, parameters, 42, config, arrays, candidate_directory)
            score = float(average_precision_score(arrays["validation"][1], predict(arrays["validation"][0])))
            tuning.append({"candidate": index, "parameters": parameters,
                           "validation_ap": score, "train_seconds": details["train_seconds"]})
            save_json(directory / "tuning.json", tuning)
        tuning_seconds = time.perf_counter() - started
        chosen = max(tuning, key=lambda item: item["validation_ap"])
        save_json(directory / "selection.json", {"criterion": "maximum validation AP; first candidate wins exact ties",
            "chosen": chosen, "tuning_wall_seconds": tuning_seconds})
        for seed in config["seeds"]:
            seed_directory = directory / f"seed_{seed}"
            completion = seed_directory / "complete.json"
            if completion.exists():
                print("Already completed", name, seed, flush=True)
                continue
            model, predict, details = train_one(name, chosen["parameters"], seed, config, arrays, seed_directory)
            validation_scores = predict(arrays["validation"][0])
            threshold = select_threshold(arrays["validation"][1], validation_scores, config["target_fpr"])
            scores = predict(arrays["test"][0])
            np.savez_compressed(seed_directory / "predictions.npz",
                                validation=validation_scores, test=scores)
            details.update(cpu_latency(predict, arrays["test"][0]))
            details.update({"model": name, "seed": seed, "parameters": chosen["parameters"],
                "threshold": threshold, "target_validation_fpr": config["target_fpr"],
                "validation_metrics": classification_metrics(arrays["validation"][1], validation_scores, threshold),
                "prepared_array_hashes": load_json(run / "prepared.json")["array_sha256"]})
            save_json(completion, details)
            if name == "logistic":
                features = load_json(run / "preprocessing.json")["features"]
                pd.DataFrame({"feature": features, "coefficient": model.coef_[0]}).to_csv(
                    seed_directory / "coefficients.csv", index=False)
            print("Completed", name, "seed", seed, flush=True)


def timing_ablation(run):
    """A validation-only diagnostic for dependence on capture-related timings."""
    config = load_json(run / "config.json")
    arrays = load_arrays(run)
    features = load_json(run / "preprocessing.json")["features"]
    retained = [index for index, feature in enumerate(features)
                if not any(word in feature.lower() for word in ["duration", "iat", "active", "idle"])]
    parameters = load_json(run / "logistic" / "selection.json")["chosen"]["parameters"]
    from .models.logistic import build

    model = build(parameters, 42, config)
    with threadpool_limits(limits=config["cpu_threads"]):
        model.fit(arrays["train"][0][:, retained], arrays["train"][1])
        scores = model.predict_proba(arrays["validation"][0][:, retained])[:, 1]
    threshold = select_threshold(arrays["validation"][1], scores, config["target_fpr"])
    save_json(run / "timing_ablation.json", {
        "partition": "validation", "model": "logistic", "seed": 42,
        "removed_features": [feature for index, feature in enumerate(features) if index not in retained],
        "remaining_features": len(retained),
        "metrics": classification_metrics(arrays["validation"][1], scores, threshold),
        "reference_metrics": load_json(run / "logistic" / "seed_42" / "complete.json")["validation_metrics"],
        "interpretation": "Sensitivity to removing a family of timings; a change alone does not establish leakage.",
    })
