![Astana IT University logo](aitu_logo_mono.png)

# DLC - Deep Learning in Cybersecurity Report

**School of Cybersecurity, Astana IT University**  
**Fall, 2026**  
**Assignment #1**  
**Data preparation and MLP-based intrusion detection**

**Rashid Mansur**  
**Ersainov Ramazan**  
**Group: CS2409**

**15 December 2026**
[[PAGEBREAK]]

## Assignment Report 1: Data preparation and MLP-based intrusion detection

## Abstract

This report evaluates binary BENIGN/ATTACK classification on the CIC-IDS2017 flow dataset. It documents a leakage-aware data audit and chronological group split, compares Logistic Regression and Histogram Gradient Boosting with a residual PyTorch multilayer perceptron (MLP), and evaluates a fixed high-packet-rate stress slice. The source archive contains 2,830,743 labeled flows across 15 labels, but the experiment trains on a deterministic 15% sample of connection groups to fit the available compute budget. The final partitions contain 278,969 Train, 58,319 Validation and 61,307 Test flows, with zero verified connection-group and exact-record overlap.

Logistic Regression achieved the highest mean Test Average Precision (AP = 0.9596) and Recall (0.5287), while the tree and MLP achieved higher Precision but detected far fewer attacks at their validation-selected thresholds. All three models had zero Recall on the high-rate slice at those fixed thresholds. The severe change in attack prevalence from Validation (0.62%) to Test (69.95%), subtype imbalance, capture-day confounding and the historical laboratory setting limit the conclusions. These results demonstrate the required evaluation workflow; they do not establish production intrusion-detection performance.

## 1. Introduction

Network intrusion detection can be framed as classifying flow records from traffic statistics. A model that performs well on a randomly shuffled dataset can still fail when traffic comes from a later time period, a new attack scenario or a changed network. CIC-IDS2017 is useful for studying this problem because it includes labeled network flows and multiple attack scenarios, but the capture schedule also creates strong changes in class composition across days [1, 2].

This assignment compares three models on one shared, connection-aware chronological split: a linear Logistic Regression baseline, a histogram gradient-boosted tree ensemble and a residual MLP. The main ranking metric is Attack Average Precision. An operating threshold is selected using Validation data and held fixed on Test. We also report threshold-dependent metrics, compute cost, a high-rate stress slice and three observed error cases.

### 1.1 Objectives

- Audit the source schema, class balance, missing and non-finite values, duplicates, constants and possible leakage.
- Exclude identifiers from model inputs and keep related flows together across a chronological Train/Validation/Test split.
- Fit imputation and scaling on Train only.
- Tune Logistic Regression and a tree ensemble on Validation using the same prepared features.
- Train a custom PyTorch MLP with normalization, dropout, class-weighted loss, AdamW and early stopping.
- Compare three seeds, select operating thresholds on Validation and evaluate a fixed high-rate slice and real Test errors.

### 1.2 Libraries, frameworks and compute environment

The recorded training environment used Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, PyTorch 2.14.1+cu130 and Matplotlib 3.10.0. The MLP ran on a Tesla T4 GPU; Logistic Regression and Histogram Gradient Boosting ran on CPU. All inference timing used CPU with two threads. Training and inference times therefore describe the recorded environment and should not be treated as hardware-independent performance figures.

## 2. Part A - Data preparation and split audit

### 2.1 Source and target

The source is the original `GeneratedLabelledFlows.zip` archive containing eight CIC-IDS2017 CSV files from 3-7 July 2017. Its verified SHA-256 is `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a`. The eight files contain 3,119,345 parsed rows and 85 columns. The audit found 2,830,743 labeled flows; the remaining 288,602 parsed rows are fully blank rows in the Thursday morning Web Attacks CSV. The binary target maps `BENIGN` to 0 and every original attack subtype to 1. Original subtypes are retained for auditing and error analysis.

The official capture schedule has BENIGN traffic on Monday and different attacks on later days [1]. This creates expected temporal and class-distribution shift. In particular, a chronological split can evaluate some attack scenarios later than the examples available during training.

**Table 1. Source and data-quality audit.**

| Audit item | Observed result | Handling / interpretation |
| --- | --- | --- |
| Raw input | 3,119,345 rows x 85 columns | Includes parsed empty rows |
| Labeled flows | 2,830,743 | Used as the full-corpus class-count denominator |
| Fully blank rows | 288,602 | Removed before modeling |
| Missing values in labeled flows | 1,358, all in `Flow Bytes/s` | Median imputation fitted on Train |
| Positive infinity | 4,376: 1,509 in `Flow Bytes/s`, 2,867 in `Flow Packets/s` | Replaced with missing before imputation |
| Negative infinity | 0 | No treatment required |
| Exact duplicate labeled records | 203 | Counted after the project's label normalization; independently checked by row SHA-256 |
| Constant numeric features | 8 | Audited and documented in the feature decision log |
| Near-constant numeric features | 4 at a 99.9% modal-share threshold | Kept or removed only according to the recorded feature rule |
| Duplicate normalized header | `Fwd Header Length` at source columns 41 and 62 | Values match row by row; duplicate is handled in the prepared schema |

The eight constant features are `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk` and `Bwd Avg Bulk Rate`. The four near-constant features are `Fwd URG Flags`, `RST Flag Count`, `CWE Flag Count` and `ECE Flag Count`.

Some fields that should normally be nonnegative contain negative values. Examples include 115 negative `Flow Duration` values, 2,891 negative `Flow IAT Min` values, 85 negative `Flow Bytes/s` values and 35 negative `Fwd Header Length` values. Extreme negative header-length values are present. These records are retained in the documented preparation but require caution when interpreting those features. The initial-window fields also contain frequent -1 values (1,441,552 backward and 1,001,189 forward), treated as possible sentinel/unknown values rather than ordinary measurements.

### 2.2 Class distribution

**Table 2. Original labels in the full labeled archive.** Percentages use 2,830,743 labeled flows.

| Original label | Flows | Share |
| --- | ---: | ---: |
| BENIGN | 2,273,097 | 80.30037% |
| DoS Hulk | 231,073 | 8.16298% |
| PortScan | 158,930 | 5.61443% |
| DDoS | 128,027 | 4.52273% |
| DoS GoldenEye | 10,293 | 0.36361% |
| FTP-Patator | 7,938 | 0.28042% |
| SSH-Patator | 5,897 | 0.20832% |
| DoS slowloris | 5,796 | 0.20475% |
| DoS Slowhttptest | 5,499 | 0.19426% |
| Bot | 1,966 | 0.06945% |
| Web Attack - Brute Force | 1,507 | 0.05324% |
| Web Attack - XSS | 652 | 0.02303% |
| Infiltration | 36 | 0.00127% |
| Web Attack - Sql Injection | 21 | 0.00074% |
| Heartbleed | 11 | 0.00039% |

BENIGN outnumbers Heartbleed by approximately 206,645 to 1. The resulting binary attack share is 19.69963% in the full archive. Rare attack classes are especially vulnerable to disappearing from a sample or split, so subtype support must accompany any subtype metric.

![Class support after group sampling and chronological purging](../artifacts/runs/20261211T191430595003Z/figures/class_support.png)

**Figure 1.** Original-label support in the sampled Train, Validation and Test partitions. The vertical scale is logarithmic because of the severe subtype imbalance.

### 2.3 Leakage controls and preprocessing

`Flow ID`, source/destination IP addresses, source/destination ports, timestamp, row identifiers and the target label are excluded from model predictors. These fields remain available as provenance or grouping metadata where needed. `Protocol` is retained as a categorical feature and one-hot encoded. Flow statistics are passed to all three models through the same 69-feature prepared matrix. The complete drop/retain decision for every input column is saved in `artifacts/runs/20261211T191430595003Z/feature_decisions.csv`.

The pipeline normalizes column names, removes fully blank and exact duplicate records, maps the binary target while keeping subtype labels, and replaces infinities with missing values. Median imputation and `StandardScaler` are fitted on Train only; Validation and Test use the frozen Train transformations. The scaler uses Train means and standard deviations. The positive loss weight for the MLP is computed from Train as `N_BENIGN / N_ATTACK = 5.9154`.

Flow duration, timing, packet and flag statistics can still encode capture-specific patterns even after identifiers are excluded. A validation-only Logistic Regression ablation removed the duration, inter-arrival-time, active-time and idle-time feature family. Validation AP increased from 0.01190 to 0.01656 in that single diagnostic. This does not prove that the remaining features are free of laboratory shortcuts; the main feature set was kept fixed for the final comparison.

### 2.4 Chronological group split and shift

The full archive is audited, and a reproducible 15% sample of connection groups is used for training under the recorded Colab compute budget. The sample seed is 2026. A group combines both directions of an endpoint pair and protocol within one capture date. The chronological boundaries are near 70% and 85% of sample flow count; whole groups crossing a boundary are purged, with a 120-second embargo. The resulting partitions differ from the target proportions by at most 0.381 percentage points, below the project's 3-point maximum.

**Table 3. Final partitions and observed shift.**

| Partition | Flows | Groups | Actual share | Attack prevalence | Time span |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 278,969 | 120,296 | 69.988% | 14.460% | 3 Jul 2017 08:56 - 6 Jul 14:30 |
| Validation | 58,319 | 38,351 | 14.631% | 0.617% | 6 Jul 14:33 - 7 Jul 14:32 |
| Test | 61,307 | 38,907 | 15.381% | 69.955% | 7 Jul 14:35 - 7 Jul 17:02 |

The split removed 26,966 records at boundaries. Pairwise overlap checks found zero shared connection-group keys and zero repeated original records between partitions. Some disjoint intervals from the same capture file appear on both sides of a boundary; this is reported separately and is not group or row overlap. Identical prepared feature patterns can occur for independent flows, so matching predictors alone are not treated as record leakage.

This split is intentionally chronological, not class-stratified. Train contains DoS, FTP/SSH, web-attack and two Infiltration attack examples in the sample; Validation contains 320 Bot and 40 PortScan attacks; Test contains 19,113 DDoS and 23,774 PortScan attacks. Heartbleed is absent from the sampled partitions. The attack prevalence therefore changes sharply across partitions, and DDoS is evaluated as a later scenario not represented in the sampled training attacks. The timestamp repair assumes unmarked hours 1-7 mean 13-19; this affects 221,845 sampled timestamps and limits the precision of temporal claims.

## 3. Part B - Classical baselines and tuning

All candidates use the same partitions and prepared features. Logistic Regression uses L2 regularization and balanced class weights. HistGradientBoosting uses balanced class weights and disables its internal early-stopping split so model selection remains on the explicit Validation partition. Validation AP selects hyperparameters; Test does not participate in tuning.

**Table 4. Logistic Regression tuning on Validation.**

| C | Validation AP | Selection |
| ---: | ---: | --- |
| 0.01 | 0.011896 | Selected |
| 0.1 | 0.009836 |  |
| 1.0 | 0.008015 |  |
| 10.0 | 0.007740 |  |

**Table 5. Histogram Gradient Boosting tuning on Validation.**

| Max leaf nodes | Minimum samples per leaf | Validation AP |
| ---: | ---: | ---: |
| 15 | 20 | 0.010348 |
| 15 | 100 | 0.011053 |
| 31 | 20 | 0.009194 |
| 31 | 100 | 0.010777 |
| 63 | 20 | 0.009792 |
| 63 | 100 | 0.009243 |

The selected tree uses 15 leaf nodes and a 100-sample minimum leaf. On seed 42, the validation-selected operating threshold was 0.6928. Baseline inference latency was measured on CPU over 30 repetitions of 1,000 prepared flows.

## 4. Part C - PyTorch MLP and operating threshold

The custom residual MLP has hidden widths 128, 128 and 64, GELU activations, LayerNorm, 0.2 dropout and a residual connection between the two width-128 blocks. A single output logit is trained with `BCEWithLogitsLoss` and the Train-derived positive weight. AdamW is used, and early stopping monitors Validation AP with patience 10. The best checkpoint is restored. The MLP has 34,433 trainable parameters.

**Table 6. MLP tuning on Validation.**

| Learning rate | Weight decay | Validation AP |
| ---: | ---: | ---: |
| 0.0003 | 0.0001 | 0.009004 |
| 0.0003 | 0.01 | 0.009001 |
| 0.001 | 0.0001 | 0.010545 |
| 0.001 | 0.01 | 0.014195 (selected) |

Each final model selects an operating threshold on Validation by maximizing Recall subject to FPR at or below 1%; the threshold is then locked for Test. The MLP thresholds were approximately 0.999905, 0.998581 and 0.999587 for seeds 42, 1024 and 2026. At these thresholds the MLP raised no Validation alerts in any seed, so Validation Recall was zero and Precision was undefined. A high AP describes ranking across all thresholds; it does not guarantee a useful chosen operating point or a calibrated probability.

![MLP learning curves](../artifacts/runs/20261211T191430595003Z/figures/learning_curves.png)

**Figure 2.** Weighted training loss and Validation AP by epoch for MLP seeds 42, 1024 and 2026. The best checkpoints were restored after early stopping.

![Validation threshold selection](../artifacts/runs/20261211T191430595003Z/figures/threshold_selection.png)

**Figure 3.** Validation Recall versus FPR for the three seed-42 models. The dashed vertical line is the 1% FPR budget. At the feasible operating points, Recall is low, especially for the MLP.

## 5. Part D - Multi-seed results, shift test and errors

### 5.1 Held-out Test comparison

Table 7 reports mean and sample standard deviation over seeds 42, 1024 and 2026. AP (Average Precision) is the primary ranking metric. Trapezoidal PR-AUC is calculated separately because it is a different summary of the precision-recall curve. The Test attack prevalence is 69.95%; a no-skill ranking would have AP near that prevalence, so Test AP must be read alongside the split composition and thresholded metrics.


**Table 7. Test metrics at validation-selected thresholds, mean +/- sample SD.**

| Model | AP | Precision | Recall | Macro F1 | Weighted F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9596 +/- 0.0000 | 0.9780 +/- 0.0000 | 0.5287 +/- 0.0000 | 0.6599 +/- 0.0000 | 0.6705 +/- 0.0000 | 0.027742 +/- 0.000000 |
| Histogram boosting | 0.9409 +/- 0.0152 | 0.9972 +/- 0.0007 | 0.1230 +/- 0.0375 | 0.3562 +/- 0.0346 | 0.3009 +/- 0.0441 | 0.000778 +/- 0.000113 |
| Residual MLP | 0.9424 +/- 0.0104 | 0.9998 +/- 0.0003 | 0.1116 +/- 0.0621 | 0.3445 +/- 0.0596 | 0.2857 +/- 0.0765 | 0.000018 +/- 0.000031 |

Logistic Regression has the strongest mean AP, Macro F1 and Recall, but its Test FPR is 2.77%, above the Validation budget. Histogram boosting and the MLP produce very few false alerts on Test but miss most attacks at the fixed thresholds. The MLP's Precision is near 1 because it raises very few alerts; this must not be mistaken for high attack coverage. Logistic Regression's zero variation across seeds reflects the same deterministic solution on the fixed data, not uncertainty across independent datasets.

![Test precision-recall curves](../artifacts/runs/20261211T191430595003Z/figures/precision_recall.png)

**Figure 4.** Test precision-recall curves for seed 42. The dashed horizontal line marks Test attack prevalence. AP and trapezoidal PR-AUC are both recorded in the run artifacts.

![Test confusion matrices](../artifacts/runs/20261211T191430595003Z/figures/confusion_matrices.png)

**Figure 5.** Seed-42 Test confusion matrices at the locked Validation thresholds. In the order TN, FP, FN, TP: Logistic Regression = 17,909, 511, 20,211, 22,676; Histogram Boosting = 18,408, 12, 38,680, 4,207; MLP = 18,419, 1, 40,917, 1,970.

### 5.2 Compute cost

Training time is the mean final-fit time across the three seeds and excludes hyperparameter search. The MLP ran on a Tesla T4; both baselines ran on CPU. Inference timing uses the same CPU setup for every model and excludes feature construction and shared preprocessing.

**Table 8. Recorded model costs.**

| Model | Final fit time (s) | CPU inference (ms / 1,000 flows) | Trainable parameters |
| --- | ---: | ---: | ---: |
| Logistic Regression | 4.94 +/- 0.52 | 0.471 +/- 0.040 | N/A |
| Histogram boosting | 22.12 +/- 0.35 | 13.721 +/- 0.298 | N/A |
| Residual MLP | 120.99 +/- 10.02 | 4.151 +/- 1.972 | 34,433 |

### 5.3 High-rate stress slice

The stress slice is fixed using the Train 95th percentile of finite original `Flow Packets/s`: 666,666.7 packets/s. Forty-eight Test rows with non-finite packet rates are excluded from both rate slices. The high-rate slice contains 943 flows: 749 BENIGN and 194 PortScan attacks (20.57% attack prevalence). It contains no DDoS. The ordinary-rate slice contains 60,316 flows with 70.75% attacks.

**Table 9. AP / Recall / FPR on Test slices with fixed model thresholds.**

| Model | Full Test | High-rate | Ordinary-rate |
| --- | --- | --- | --- |
| Logistic Regression | 0.9596 / 0.5287 / 0.02774 | 0.2971 / 0 / 0 | 0.9631 / 0.5311 / 0.02897 |
| Histogram boosting | 0.9409 / 0.1230 / 0.000778 | 0.4246 / 0 / 0.004005 | 0.9441 / 0.1236 / 0.000642 |
| Residual MLP | 0.9424 / 0.1116 / 0.000018 | 0.5379 / 0 / 0 | 0.9452 / 0.1122 / 0.000019 |

Values are AP / Recall / FPR. All three models have zero Recall on the high-rate slice at their Validation-selected thresholds. The MLP has the highest high-rate AP, but it still raises no true attack alerts at that operating point. Slice AP also changes with the slice's class prevalence, so it cannot be compared in isolation.

![Shift-slice comparison](../artifacts/runs/20261211T191430595003Z/figures/shift_comparison.png)

**Figure 6.** Recall and FPR on full Test, high-rate Test and ordinary-rate Test using fixed model weights and thresholds.

### 5.4 Observed error cases

Three distinct seed-42 examples were selected from actual Test predictions. Scores are model outputs; a prediction is ATTACK only if its score reaches that model's own Validation-selected threshold.

**Table 10. Observed disagreements and errors.**

| Case | True label and scenario | Logistic score / decision | Tree score / decision | MLP score / decision |
| --- | --- | --- | --- | --- |
| 1. Missed attack | DDoS, Friday DDoS capture | 0.999899 / ATTACK | 0.557547 / BENIGN | 0.996894 / BENIGN |
| 2. MLP false alert | BENIGN, Friday PortScan capture | 0.276061 / BENIGN | 0.000000 / BENIGN | 0.999944 / ATTACK |
| 3. Model disagreement | BENIGN, Friday PortScan capture | 0.860307 / BENIGN | 0.870634 / ATTACK | 0.784325 / BENIGN |

In Case 1, the DDoS flow has high packet-length variance (4,572,451.6, about the 98.1st Train percentile) and a high backward-segment mean. Logistic Regression detects it, while the tree score stays below its threshold. The MLP score is close to 1 but remains below its unusually strict threshold of 0.999905, so the flow is missed. This illustrates the separation between ranking and the selected operating point.

In Case 2, the original label is BENIGN. Its MLP score (0.999944) barely exceeds the seed-42 threshold (0.999905), while the two baselines remain below their thresholds. The feature record includes a large forward inter-arrival standard deviation (25.6 million, about the 91.9th Train percentile). This is a concrete false alert, not proof that one feature caused the MLP decision.

In Case 3, all models assign fairly high scores, but only the tree crosses its lower threshold (0.692778). The original flow is BENIGN. Its `min_seg_size_forward` is at about the 97.6th Train percentile, while other listed features are less unusual. The differing decisions reflect learned model boundaries and thresholds; logistic feature contributions explain only the linear baseline, not the MLP or tree.

## 6. Conclusion

The assignment pipeline provides a documented data audit, removes identifier and timing metadata from predictors, keeps connection groups independent across chronological partitions and fits preprocessing only on Train. It compares all three model families on the same prepared features, selects hyperparameters and operating thresholds using Validation, reports three seeds and evaluates a fixed high-rate slice plus observed errors.

On this split, Logistic Regression is the strongest model by mean Test AP, Recall and Macro F1, but its false-positive rate increases from the Validation constraint to 2.77% on Test. Histogram boosting and the MLP have lower Test FPR and higher Precision but recover only about 12.3% and 11.2% of attacks. None detects any attack in the high-rate slice at its fixed threshold. The MLP demonstrates that a deep model can rank flows usefully while a conservative operating threshold still yields poor Recall.

The conclusions are bounded by a deterministic 15% group sample, rare subtype support, day-linked attack scenarios, timestamp repair assumptions and one historical laboratory environment. Validation and Test attack prevalence are dramatically different, and Test contains DDoS not represented in sampled Train. Independent datasets, additional attack scenarios and new threshold selection on a future validation period are required before making operational claims. This work is a coursework benchmark, not evidence of production readiness.

## 7. AI assistance disclosure

Generative AI assisted with implementation and explanatory drafts in the project. For this report, OpenAI Codex reviewed the supplied assignment requirements and existing saved artifacts, organized the verified results into the report, and prepared the report and notebook deliverables. No new model training run was performed for this document. The student must inspect the notebook and results, verify the description of their own contributions, and update this disclosure if other AI tools or assistance were used.


[[PAGEBREAK]]

## Reference List

1. I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani. "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization." ICISSP, 2018. [CIC-IDS2017 dataset page](https://www.unb.ca/cic/datasets/ids-2017.html).
2. G. Engelen, V. Rimmer and W. Joosen. "Troubleshooting an Intrusion Detection Dataset, the CICIDS2017 Case Study." IEEE SPW, 2021. [Study and dataset limitations](https://intrusion-detection.distrinet-research.be/WTMC2021/).
3. Y. Gorishniy, I. Rubachev, V. Khrulkov and A. Babenko. "Revisiting Deep Learning Models for Tabular Data." NeurIPS, 2021. [Paper](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html).
4. L. Grinsztajn, E. Oyallon and G. Varoquaux. "Why do tree-based models still outperform deep learning on typical tabular data?" NeurIPS, 2022. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf).
5. scikit-learn documentation. [Data leakage and preprocessing](https://scikit-learn.org/stable/common_pitfalls.html), [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) and [decision thresholds](https://scikit-learn.org/stable/modules/classification_threshold.html).
6. PyTorch documentation. [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html), [reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) and [benchmarking](https://docs.pytorch.org/docs/stable/benchmark_utils.html).

## Project files

The saved experiment, full per-feature decision ledger, split audit, model weights, predictions, figures and verification records are in `artifacts/runs/20261211T191430595003Z/`. `Assignment1_Submission.ipynb` is the results notebook for review; `Assignment1_Colab.ipynb` runs a new experiment from the packaged project archive. Detailed commands and environment notes are in `docs/REPRODUCIBILITY.md`.
