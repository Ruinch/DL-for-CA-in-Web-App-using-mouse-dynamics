# Understanding and defending the assignment

## Explain the full pipeline

Each CSV row describes a completed network flow. We clean its numerical features and train a model to distinguish normal traffic from attacks. We compare the resulting score with a threshold to decide whether to raise an alert.

The three models receive the same rows and features. Logistic Regression tests how well a linear boundary works. HistGradientBoosting builds a sequence of trees that improve the current predictions. The MLP learns nonlinear combinations of features through hidden layers.

## Why we use three partitions

Train is used to fit model weights and preprocessing. Validation is used to select hyperparameters, the stopping epoch and the decision threshold. Test evaluates the final fixed approach. Tuning on Test would let held-out information influence our decisions and make the generalization estimate optimistic.

Related flows can repeat. We therefore group both directions of a connection and remove whole groups that cross chronological boundaries. `split_audit.json` should show zero group and original-record overlap. The time embargo reduces dependence between nearby flows. Know the actual split fractions and explain why they differ slightly from the targets.

## Why IP addresses, ports and timestamps are excluded

In a laboratory dataset, a particular IP address, port or time can match an attack schedule. A model could memorize the setup. We retain these fields for grouping and provenance checks while classifying flow behaviour through numerical statistics. Durations and counters also need review because they may reflect laboratory settings. `feature_decisions.csv` records the decision for each column. A validation-only ablation checks how much the linear model depends on the family of timing features.

## What preprocessing does

Infinite values become missing values. Missing values are filled with the Train median. StandardScaler subtracts the Train mean and divides by the Train standard deviation. This reduces the effect of different measurement scales on optimization. Validation and Test use the same fitted values. See `test_scaler_uses_train_only` in [tests/checks.py](../tests/checks.py).

## How the MLP works

The default hidden widths are 128, 128 and 64. Linear layers learn weighted combinations of inputs. GELU adds nonlinearity. LayerNorm normalizes each example's hidden representation. Dropout randomly disables some activations during training to help regularization. The residual connection adds a block's input to its transformed representation and helps gradients pass through the network.

The last layer produces one logit. `BCEWithLogitsLoss` combines sigmoid and binary cross-entropy in a numerically stable calculation. Its positive weight is the number of BENIGN training flows divided by the number of ATTACK training flows. AdamW updates the weights and applies weight decay separately. The learning rate controls the step size. Early stopping monitors Validation AP and restores the best epoch's weights.

## What the metrics mean

| Metric | Simple explanation |
| --- | --- |
| Precision | Of all raised alerts, what fraction were real attacks? |
| Recall | What fraction of all real attacks did the model detect? |
| FPR | What fraction of normal flows incorrectly triggered an alert? |
| Macro F1 | The mean F1 for BENIGN and ATTACK, giving both classes equal weight |
| Weighted F1 | The mean class F1 weighted by each class's number of examples |
| AP | Attack ranking quality across the precision-recall curve; the main ranking metric |
| Trapezoidal PR-AUC | A separate calculation of the area under the precision-recall curve |

An FPR of 1% means about 10 false alerts per 1,000 normal flows under that distribution. Precision also depends on how common attacks are. When attacks are rare, even a small FPR can produce many false alerts among all alerts.

## Why threshold selection is separate

A score and an alert decision answer different questions. We evaluate thresholds on Validation, require FPR at most 1% and choose the largest feasible Recall. If the feasible threshold detects few attacks, that is the observed cost of the budget. We keep the threshold fixed on Test, where the actual FPR may increase.

## Why we use three seeds

The MLP's initial weights and batch order change across seeds. Three runs show sensitivity to this randomness on one fixed split. We report the mean and sample standard deviation. This is not a confidence interval for performance across all real networks. Identical scores across seeds are possible for a deterministic baseline.

## How to explain an observed error

Open `error_cases.csv`, choose a row and check its original label. Compare each model's score with its own threshold. Then use `error_case_features.csv` to inspect original feature values and their position relative to Train. Consider whether the flow resembles the other class in its observed statistics or whether the operating threshold is too strict for that example. For a rare attack, also state its actual support.

The coefficients and feature contributions in the table explain Logistic Regression. They are not an exact explanation of a neural network decision. Distances from class medians provide geometric context, while the MLP's full boundary depends on all of its weights and activations.

## Practice answers

**What is the objective?** We compare a linear model, a tree ensemble and a residual MLP for binary network intrusion detection under one shared evaluation protocol.

**How did you prevent leakage?** We kept connection groups together, purged groups crossing chronological boundaries and fitted preprocessing exclusively on the training partition.

**Why did you select this threshold?** We maximized validation recall subject to a one-percent false positive rate budget, then fixed that threshold before test evaluation.

**Why can the tree model perform well?** Tree ensembles can represent irregular interactions in tabular flow statistics. The observed ranking also depends on the data split, preprocessing and tuning budget.

**What does the stress test show?** It compares fixed models on unusually high packet-rate flows using a cutoff learned from Train. It measures this particular slice and its class composition.

**What are the main limitations?** We use a sampled historical laboratory dataset, approximate timestamp repair, one fixed chronological split and limited training seeds. Rare attack support and shared capture conditions restrict generalization claims.

## Before the defence

Use `report.md` and [reports/RESULTS.md](../reports/RESULTS.md) to find the actual AP, Recall and FPR for every model. Know the Train, Validation and Test sizes, the number of features, the best MLP epoch, the selected thresholds and three observed errors. Prepare your own conclusion about detection quality, false alerts and computational cost. Read [AI_USAGE.md](AI_USAGE.md) and record only the contributions you have actually verified.
