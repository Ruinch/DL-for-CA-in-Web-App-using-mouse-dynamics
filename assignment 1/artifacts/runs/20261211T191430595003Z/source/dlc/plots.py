"""Figures use saved predictions from the fixed experiment."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .common import load_json


NAMES = {"logistic": "Logistic regression", "tree": "Histogram boosting", "mlp": "Residual MLP"}


def create_figures(run, y_test, validation_y, predictions, metadata, metrics):
    directory = run / "figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    distributions = pd.read_csv(run / "class_distributions.csv", index_col=0)
    axis = distributions.plot.bar(figsize=(12, 5), logy=True)
    axis.set_ylabel("Flows (log scale)")
    axis.set_xlabel("Original traffic label")
    axis.set_title("Class support after group sampling and chronological purging")
    plt.tight_layout()
    plt.savefig(directory / "class_support.png")
    plt.close()
    figure, axis = plt.subplots(figsize=(7, 5))
    for name, saved in predictions.items():
        precision, recall, _ = precision_recall_curve(y_test, saved["test"])
        axis.plot(recall, precision, label=NAMES[name])
    axis.axhline(y_test.mean(), color="gray", linestyle="--", label="Attack prevalence")
    axis.set(xlabel="Recall", ylabel="Precision", title="Test precision-recall curves, seed 42", xlim=(0, 1), ylim=(0, 1.02))
    axis.legend()
    figure.tight_layout()
    figure.savefig(directory / "precision_recall.png")
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, name in zip(axes, NAMES):
        threshold = metadata[name]["threshold"]
        ConfusionMatrixDisplay.from_predictions(y_test, predictions[name]["test"] >= threshold,
            labels=[0, 1], display_labels=["BENIGN", "ATTACK"], ax=axis, colorbar=False, cmap="Blues")
        axis.set_title(NAMES[name])
    figure.suptitle("Test decisions at validation-selected thresholds, seed 42")
    figure.tight_layout()
    figure.savefig(directory / "confusion_matrices.png")
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for seed in load_json(run / "config.json")["seeds"]:
        history = pd.read_csv(run / "mlp" / f"seed_{seed}" / "learning_curve.csv")
        axes[0].plot(history.epoch, history.train_weighted_loss, label=f"seed {seed}")
        axes[1].plot(history.epoch, history.validation_ap, label=f"seed {seed}")
    axes[0].set(xlabel="Epoch", ylabel="Weighted training loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation AP")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(directory / "learning_curves.png")
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(7, 5))
    for name, saved in predictions.items():
        fpr, recall, _ = roc_curve(validation_y, saved["validation"])
        axis.plot(fpr, recall, label=NAMES[name])
        point = metadata[name]["validation_metrics"]
        axis.scatter(point["fpr"], point["recall"])
    axis.axvline(load_json(run / "config.json")["target_fpr"], color="gray", linestyle="--")
    axis.set(xlabel="False positive rate", ylabel="Recall", xlim=(0, 0.05), ylim=(0, 1.02),
             title="Validation operating points, seed 42")
    axis.legend()
    figure.tight_layout()
    figure.savefig(directory / "threshold_selection.png")
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ["recall", "fpr"]):
        pivot = metrics.groupby(["model", "slice"])[metric].mean().unstack()
        pivot.rename(index=NAMES).plot.bar(ax=axis)
        axis.set_ylabel(metric.upper() if metric == "fpr" else "Recall")
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(directory / "shift_comparison.png")
    plt.close(figure)
