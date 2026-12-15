"""One metric definition and threshold policy for every model."""

import time

import numpy as np
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, roc_curve)


def select_threshold(y, scores, target_fpr):
    fpr, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
    # Keep the reject-all sentinel representable in the score dtype. NumPy
    # may cast a Python scalar back to float32 during vector comparison.
    thresholds = thresholds.astype("float64")
    score_dtype = np.result_type(np.asarray(scores).dtype, np.float32)
    maximum = np.asarray(scores, dtype=score_dtype).max()
    thresholds[0] = float(np.nextafter(maximum, np.asarray(np.inf, dtype=score_dtype)))
    feasible = np.flatnonzero(fpr <= target_fpr)
    selected = max(feasible, key=lambda i: (recall[i], -fpr[i], thresholds[i]))
    return float(thresholds[selected])


def classification_metrics(y, scores, threshold):
    if not len(y):
        return {"rows": 0, "attacks": 0, "attack_prevalence": None, "ap": None,
                "pr_auc_trapezoid": None, "precision": None, "recall": None,
                "macro_f1": None, "weighted_f1": None, "fpr": None,
                "tn": 0, "fp": 0, "fn": 0, "tp": 0, "threshold": threshold,
                "metric_note": "Empty slice; metrics are unavailable."}
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    both_classes = np.unique(y).size == 2
    pr_auc = None
    ap = None
    if both_classes:
        precision_curve, recall_curve, _ = precision_recall_curve(y, scores)
        pr_auc = float(auc(recall_curve, precision_curve))
        ap = float(average_precision_score(y, scores))
    return {
        "rows": len(y), "attacks": int(np.sum(y == 1)),
        "attack_prevalence": float(np.mean(y == 1)) if len(y) else None,
        "ap": ap, "pr_auc_trapezoid": pr_auc,
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "recall": float(tp / (tp + fn)) if tp + fn else None,
        "macro_f1": float(f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, predicted, labels=[0, 1], average="weighted", zero_division=0)),
        "fpr": float(fp / (fp + tn)) if fp + tn else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": threshold,
        "metric_note": "AP requires both classes; precision requires predicted attacks; recall/FPR require their respective true class.",
    }


def cpu_latency(predict, matrix, repeats=30):
    # This is batch latency on preprocessed input; preprocessing is timed separately.
    batch = matrix[:1000]
    predict(batch)
    measurements = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(batch)
        measurements.append((time.perf_counter() - start) * 1000 * 1000 / len(batch))
    return {"inference_ms_per_1000": float(np.median(measurements)),
            "inference_iqr_ms_per_1000": float(np.subtract(*np.percentile(measurements, [75, 25]))),
            "inference_actual_batch_size": len(batch), "inference_repeats": repeats,
            "inference_device": "cpu"}
