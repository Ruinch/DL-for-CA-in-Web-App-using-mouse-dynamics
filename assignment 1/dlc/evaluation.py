"""Open the held-out labels only after all model selections have been saved."""

import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .common import load_json, save_json
from .metrics import classification_metrics
from .plots import NAMES, create_figures
from .preprocessing import feature_frame
from .training import load_arrays


def error_analysis(run, arrays, predictions, metadata):
    test = pd.read_pickle(run / "test_flows.pkl")
    train = pd.read_pickle(run / "train_flows.pkl")
    y = arrays["test"][1]
    decisions = {name: saved["test"] >= metadata[name]["threshold"]
                 for name, saved in predictions.items()}
    support = test["_label"].value_counts()
    missing_attack = np.flatnonzero((y == 1) & ~decisions["mlp"])
    benign_alarm = np.flatnonzero((y == 0) & decisions["mlp"])
    disagreements = np.flatnonzero(decisions["mlp"] != decisions["tree"])
    selected = []
    if len(missing_attack):
        index = min(missing_attack, key=lambda item: support[test.iloc[item]["_label"]])
        selected.append(("MLP missed attack; least-supported available subtype", int(index)))
    if len(benign_alarm):
        index = max(benign_alarm, key=lambda item: float(test.iloc[item]["Flow Packets/s"]) if np.isfinite(test.iloc[item]["Flow Packets/s"]) else -np.inf)
        selected.append(("MLP false alarm; highest finite packet rate among false alarms", int(index)))
    used = {index for _, index in selected}
    for index in disagreements:
        if int(index) not in used:
            selected.append(("MLP and tree disagree", int(index)))
            break
    errors = np.flatnonzero(np.any([decision != y for decision in decisions.values()], axis=0))
    for index in errors:
        if len(selected) >= 3:
            break
        if int(index) not in {item[1] for item in selected}:
            selected.append(("Additional observed model error", int(index)))
    features = load_json(run / "preprocessing.json")["features"]
    linear = joblib.load(run / "logistic" / "seed_42" / "model.joblib")
    train_features = feature_frame(train)
    class_centres = {label: np.median(arrays["train"][0][arrays["train"][1] == label], axis=0)
                     for label in [0, 1]}
    rows, feature_rows, paragraphs = [], [], []
    for number, (kind, index) in enumerate(selected, 1):
        row = test.iloc[index]
        record = {"case": number, "selection": kind, "test_index": index,
                  "source_file": row["_source"], "source_row_zero_based": int(row["_row"]),
                  "label": row["_label"], "timestamp": row["_start"].isoformat(),
                  "packet_rate": float(row["Flow Packets/s"]) if np.isfinite(row["Flow Packets/s"]) else None}
        for name in NAMES:
            record[f"{name}_score"] = float(predictions[name]["test"][index])
            record[f"{name}_threshold"] = metadata[name]["threshold"]
            record[f"{name}_decision"] = "ATTACK" if decisions[name][index] else "BENIGN"
        rows.append(record)
        contributions = arrays["test"][0][index] * linear.coef_[0]
        important = np.argsort(np.abs(contributions))[-5:][::-1]
        for feature_index in important:
            feature = features[feature_index]
            value = float(feature_frame(test.iloc[[index]])[feature].iloc[0])
            observed = train_features[feature].dropna().to_numpy()
            rank = float(np.mean(observed <= value)) if len(observed) and np.isfinite(value) else None
            feature_rows.append({"case": number, "feature": feature,
                "original_value": value if np.isfinite(value) else None,
                "train_percentile": rank,
                "linear_logit_contribution": float(contributions[feature_index])})
        distances = {label: float(np.linalg.norm(arrays["test"][0][index] - centre))
                     for label, centre in class_centres.items()}
        paragraphs.append(
            f"### Case {number}\n\n{kind}. Source `{record['source_file']}`, data-row index "
            f"{record['source_row_zero_based']}, original label `{record['label']}`. "
            f"MLP score {record['mlp_score']:.6f} at threshold {record['mlp_threshold']:.6f}; "
            f"tree score {record['tree_score']:.6f} at threshold {record['tree_threshold']:.6f}. "
            f"Distances to the BENIGN and ATTACK training medians in scaled feature space are "
            f"{distances[0]:.3f} and {distances[1]:.3f}.\n\n"
            "The accompanying feature table gives original values, training percentiles and exact "
            "contributions to the logistic baseline's logit. Use those observations to discuss "
            "overlap between traffic classes and the effect of the selected threshold. "
            "Median distances describe geometry; they do not reproduce the MLP or tree decision rule. "
            "A feature contribution from the logistic model explains that baseline only.\n")
    pd.DataFrame(rows).to_csv(run / "error_cases.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(run / "error_case_features.csv", index=False)
    note = f"Selected {len(rows)} distinct observed error/disagreement cases from seed 42.\n\n"
    if len(rows) < 3:
        note += "Fewer than three distinct qualifying cases were available. Additional evaluation data are needed for the three-case requirement.\n\n"
    (run / "error_analysis.md").write_text("# Error analysis\n\n" + note + "\n".join(paragraphs), encoding="utf-8")
    return len(rows)


def evaluate(run):
    config = load_json(run / "config.json")
    # Require the complete benchmark before opening the final comparison.
    metadata = {}
    for name in NAMES:
        metadata[name] = {seed: load_json(run / name / f"seed_{seed}" / "complete.json")
                          for seed in config["seeds"]}
    arrays = load_arrays(run)
    test = pd.read_pickle(run / "test_flows.pkl")
    preprocessing = load_json(run / "preprocessing.json")
    rates = test["Flow Packets/s"].to_numpy()
    finite = np.isfinite(rates)
    high = finite & (rates > preprocessing["high_rate_threshold"])
    slices = {"full_test": np.ones(len(test), dtype=bool), "high_rate": high,
              "ordinary_rate": finite & ~high}
    save_json(run / "shift_definition.json", {
        "feature": "Flow Packets/s", "threshold_train_quantile": 0.95,
        "threshold": preprocessing["high_rate_threshold"],
        "excluded_from_rate_slices_nonfinite_rows": int((~finite).sum()),
        "slices": {name: {"rows": int(mask.sum()), "groups": int(test.loc[mask, "_group"].nunique()),
                           "class_counts": test.loc[mask, "_label"].value_counts().to_dict()}
                   for name, mask in slices.items()},
    })
    metrics, subtypes, seed42_predictions = [], [], {}
    for name in NAMES:
        for seed in config["seeds"]:
            details = metadata[name][seed]
            with np.load(run / name / f"seed_{seed}" / "predictions.npz") as archive:
                saved = {key: archive[key] for key in archive.files}
            if len(saved["test"]) != len(test):
                raise ValueError("Saved predictions have a different length from the prepared Test.")
            for slice_name, mask in slices.items():
                result = classification_metrics(arrays["test"][1][mask], saved["test"][mask], details["threshold"])
                result.update({"model": name, "seed": seed, "slice": slice_name,
                    "train_seconds": details["train_seconds"], "training_device": details["training_device"],
                    "inference_ms_per_1000": details["inference_ms_per_1000"],
                    "inference_iqr_ms_per_1000": details["inference_iqr_ms_per_1000"],
                    "trainable_parameters": details["trainable_parameters"]})
                metrics.append(result)
            predicted = saved["test"] >= details["threshold"]
            for label in load_json(run / "data_audit.json")["raw_class_counts"]:
                mask = test["_label"].eq(label).to_numpy()
                count = int(mask.sum())
                detected = ~predicted[mask] if label == "BENIGN" else predicted[mask]
                subtypes.append({"model": name, "seed": seed, "subtype": label, "support": count,
                    "correct_detection_rate": float(detected.mean()) if count else None})
            if seed == 42:
                seed42_predictions[name] = saved
    frame = pd.DataFrame(metrics)
    frame.to_csv(run / "metrics_by_seed.csv", index=False)
    pd.DataFrame(subtypes).to_csv(run / "subtype_detection.csv", index=False)
    columns = ["ap", "pr_auc_trapezoid", "precision", "recall", "macro_f1", "weighted_f1", "fpr",
               "train_seconds", "inference_ms_per_1000", "trainable_parameters"]
    summary = frame.loc[frame["slice"].eq("full_test")].groupby("model")[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary.to_csv(run / "benchmark_summary.csv")
    # Include common preprocessing as a separate measured component.
    preprocessor = joblib.load(run / "preprocessor.joblib")
    batch = feature_frame(test.iloc[:1000])[preprocessor["features"]]
    times = []
    preprocessor["pipeline"].transform(batch)
    with threadpool_limits(limits=config["cpu_threads"]):
        for _ in range(30):
            start = time.perf_counter()
            preprocessor["pipeline"].transform(batch)
            times.append((time.perf_counter() - start) * 1e6 / len(batch))
    save_json(run / "preprocessing_latency.json", {
        "ms_per_1000": float(np.median(times)), "repeats": 30,
        "scope": "imputation and scaling; excludes CSV parsing and feature-frame construction"})
    seed42_metadata = {name: seeds[42] for name, seeds in metadata.items()}
    create_figures(run, arrays["test"][1], arrays["validation"][1], seed42_predictions, seed42_metadata, frame)
    cases = error_analysis(run, arrays, seed42_predictions, seed42_metadata)
    report(run, summary, frame, cases)
    save_json(run / "evaluation_complete.json", {"models": list(NAMES), "seeds": config["seeds"],
        "observed_error_cases": cases, "meets_three_error_case_requirement": cases >= 3})
    print(summary.to_string(), flush=True)
    print("Saved the comparison, figures and error analysis to", run, flush=True)


def report(run, summary, metrics, error_count):
    split = load_json(run / "split_audit.json")
    audit = load_json(run / "data_audit.json")
    preprocessing = load_json(run / "preprocessing.json")
    display = pd.DataFrame(index=summary.index)
    for metric in ["ap", "precision", "recall", "macro_f1", "weighted_f1", "fpr", "train_seconds", "inference_ms_per_1000"]:
        display[metric] = [f"{row[metric + '_mean']:.4f} ± {row[metric + '_std']:.4f}" for _, row in summary.iterrows()]
    best = summary["ap_mean"].idxmax()
    text = "# CIC-IDS2017 benchmark report\n\n"
    text += f"This report was generated from completed runs. The largest mean Test AP was obtained by {NAMES[best]} ({summary.loc[best, 'ap_mean']:.4f}). Models were selected using Validation AP.\n\n"
    text += "## Data and protocol\n\n"
    text += f"The full archive audit counted {audit['raw_labeled_rows']:,} labeled rows. A seeded group sample retained {audit['sample_rows']:,} usable, deduplicated rows before boundary purging. The nominal group inclusion probability was {audit['sample_fraction']:.0%}. Actual split fractions are {split['actual_fractions']}. Purging excluded {split['purged_rows']:,} rows. The input contains {preprocessing['feature_count']} prepared features.\n\n"
    text += "The target is binary BENIGN/ATTACK. The original attack subtype is preserved. Training, validation and test groups have zero verified connection-group and record overlap. Shared capture files, class supports and clock assumptions are documented in the audit files.\n\n"
    text += "## Test comparison\n\nMean ± sample standard deviation across three seeds. AP is the primary PR summary. The separate trapezoidal area is available in benchmark_summary.csv. Inference uses CPU for every model. Training device is recorded per seed.\n\n"
    text += display.to_markdown() + "\n\n"
    text += "## Shift and errors\n\n"
    text += "The high-rate slice uses a packet-rate cutoff fitted at the 95th percentile of Train. We retain each model's original threshold and weights. Figures and shift_definition.json show slice support and attack prevalence, which also affects AP.\n\n"
    for name in NAMES:
        means = metrics.loc[metrics.model.eq(name)].groupby("slice")[["ap", "recall", "fpr"]].mean()
        text += f"{NAMES[name]}\n\n" + means.to_markdown() + "\n\n"
    text += f"The error analysis contains {error_count} distinct observed cases. See error_analysis.md and the accompanying original feature values.\n\n"
    text += "## Limits and interpretation\n\n"
    text += "Group sampling can remove rare subtypes, chronological evaluation changes attack support, and all data come from one historical laboratory environment. The metadata clock repair is a documented assumption. Three-seed variation measures training randomness on one fixed split. It does not measure uncertainty across independent real-world networks. Binary weighting does not equalize individual attack subtypes. Feature-vector coincidences are reported separately from connection overlap. A strong validation/test score alone cannot establish real deployment performance.\n\n"
    text += "## Attribution\n\n"
    text += "Dataset authors: Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, ICISSP 2018. See README.md and reports/Assignment1_Report.pdf for data provenance and methodological sources. Generative AI assisted the implementation and explanatory drafts. The student should inspect the saved runs, check the cases and record their verified contributions before submission.\n"
    (run / "report.md").write_text(text, encoding="utf-8")
