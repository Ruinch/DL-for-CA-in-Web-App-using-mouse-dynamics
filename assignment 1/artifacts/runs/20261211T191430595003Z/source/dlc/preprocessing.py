"""Fit the feature decisions, imputer and scaler exclusively on Train."""

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import save_json
from .data import IDENTIFIERS


def feature_frame(part):
    features = part[[name for name in part if not name.startswith("_")]].copy()
    for number, label in [(1, "icmp"), (6, "tcp"), (17, "udp")]:
        features[f"protocol_{label}"] = part["_protocol"].eq(number).astype(float)
    features["protocol_other"] = (~part["_protocol"].isin([1, 6, 17])).astype(float)
    return features.replace([np.inf, -np.inf], np.nan)


def prepare_arrays(parts, audit, output, config):
    train = feature_frame(parts["train"])
    y_train = parts["train"]["_label"].ne("BENIGN").astype("int64").to_numpy()
    decisions = []
    retained = []
    for name in audit["raw_schema"]:
        if name in IDENTIFIERS:
            decisions.append({"feature": name, "decision": "metadata only", "reason": "identity or capture-time shortcut"})
        elif name == "Label":
            decisions.append({"feature": name, "decision": "target only", "reason": "binary target; original subtype retained in metadata"})
        elif name == "Protocol":
            decisions.append({"feature": name, "decision": "one-hot encoded", "reason": "protocol identifiers have no numeric ordering"})
    for name in train:
        series = train[name]
        observed = series.dropna()
        dominant = float(observed.value_counts(normalize=True).iloc[0]) if len(observed) else None
        duplicate_of = name[:-2] if name.endswith(".1") else None
        if observed.nunique() < 2:
            decision, reason = "drop", "all missing or constant on Train"
        elif duplicate_of in train and series.equals(train[duplicate_of]):
            decision, reason = "drop", f"equal to {duplicate_of} on Train"
        else:
            decision, reason = "retain", "flow statistic available at completed-flow inference"
            retained.append(name)
        univariate_ap = None
        if len(observed) and observed.nunique() > 1:
            score = series.fillna(observed.median()).to_numpy()
            univariate_ap = float(max(average_precision_score(y_train, score),
                                      average_precision_score(y_train, -score)))
        decisions.append({"feature": name, "decision": decision, "reason": reason,
                          "train_dominant_share": dominant,
                          "near_constant_on_train": dominant is not None and dominant >= config["near_constant_share"],
                          "train_univariate_ap": univariate_ap,
                          "review_for_shortcuts": univariate_ap is not None and univariate_ap >= 0.98})
    if not retained:
        raise ValueError("No variable training features remain.")
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    pipeline.fit(train[retained])
    arrays = {}
    prediction_hashes = {}
    for name, part in parts.items():
        raw = feature_frame(part)[retained]
        matrix = pipeline.transform(raw).astype("float32")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite values remain after preprocessing in {name}.")
        arrays[name] = (matrix, part["_label"].ne("BENIGN").astype("int64").to_numpy())
        np.savez_compressed(output / f"{name}.npz", x=matrix, y=arrays[name][1])
        part.to_pickle(output / f"{name}_flows.pkl")
        prediction_hashes[name] = set(pd.util.hash_pandas_object(raw, index=False))
    overlaps = {}
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        overlaps[f"{left}_vs_{right}"] = len(prediction_hashes[left] & prediction_hashes[right])
    pd.DataFrame(decisions).to_csv(output / "feature_decisions.csv", index=False)
    joblib.dump({"features": retained, "pipeline": pipeline}, output / "preprocessor.joblib")
    rates = parts["train"]["Flow Packets/s"].replace([np.inf, -np.inf], np.nan).dropna()
    if rates.empty:
        raise ValueError("No finite training packet rates for the planned stress slice.")
    save_json(output / "preprocessing.json", {
        "features": retained, "feature_count": len(retained), "fit_partition": "train",
        "imputation": "median", "scaling": "StandardScaler, training mean and standard deviation",
        "train_positive_weight": float((y_train == 0).sum() / (y_train == 1).sum()),
        "high_rate_threshold": float(rates.quantile(0.95)),
        "identical_predictor_patterns_across_parts": overlaps,
        "overlap_interpretation": "Different independent flows can have identical statistics. Connection and record overlap are checked separately.",
    })
    return arrays
