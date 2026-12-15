# Research notes for Deep Learning in Cybersecurity Assignment 1

Sources and the local environment were checked on December 11, 2026.

These are the original planning notes written before implementation and training. At that point, the repository contained the mouse-dynamics authentication thesis README but no CIC-IDS2017 CSV files, notebook or training scripts. The experiment has since been implemented and run. See [README.md](../README.md) for the implemented protocol and [reports/RESULTS.md](../reports/RESULTS.md) for observed results. In particular, these notes initially proposed RobustScaler; the implementation uses StandardScaler.

## Task and research question

The proposed main task is binary attack detection: `BENIGN = 0`, with every original attack mapped to `1`. The original attack subtype is retained for class-distribution tables and missed-attack analysis. The assignment permits binary classification with `BCEWithLogitsLoss` but does not require a single task formulation. Binary classification is the working choice in this project.

The research question is how Logistic Regression, HistGradientBoosting and an MLP differ in detection quality, false positive rate and computational cost on the same chronological split, including high-rate flows.

The hypotheses are that a tree ensemble will provide a strong baseline for tabular features, an MLP may compete after scaling and regularization, and performance on changed traffic will depend on the features and scenario. Gorishniy et al. support a ResNet-style network as a reasonable tabular baseline. Grinsztajn et al. report advantages for trees on many of the medium-sized tasks they studied. Neither paper determines the winner on our CIC-IDS2017 split in advance. [Gorishniy et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html), [Grinsztajn et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf)

## Dataset findings

CIC-IDS2017 was captured on July 3-7, 2017. Monday contains normal traffic, while the remaining days include different attack scenarios. This creates a natural change in class composition under chronological splitting. The official downloads include `GeneratedLabelledFlows.zip` and `MachineLearningCSV.zip`. Our first candidate is the version containing timestamps and flow identifiers needed to check groups. The selected archive's headers must confirm its contents. [Official CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html)

| Day | Scenarios in the official description |
| --- | --- |
| Monday | BENIGN |
| Tuesday | FTP-Patator, SSH-Patator |
| Wednesday | DoS, Heartbleed |
| Thursday | Web attacks, Infiltration |
| Friday | Botnet, PortScan, DDoS |

Schedule source: [UNB](https://www.unb.ca/cic/datasets/ids-2017.html).

During the initial check, the official download form returned `Server error`. Downloading the archive and verifying its bytes were still pending. A mirror must preserve provenance, capture files and the necessary metadata. Reproducibility records should include the URL, download date, SHA-256, CSV filenames and file sizes. [Download form checked during planning](https://cicresearch.ca/CICDataset/CIC-IDS-2017/)

Engelen, Rimmer and Joosen identified problems with flow generation, feature extraction and labeling. Their revised version changes a substantial part of the data. The main experiment is planned on the original version with a documented audit. Using the corrected version would require an explicit version label and a separate experiment. [Engelen et al., 2021](https://intrusion-detection.distrinet-research.be/WTMC2021/)

Specific concerns include the duplicate `Fwd Header Length` column, TCP flag counter errors and the possibility of learning server timeout settings through duration features. A strong association between a feature and the label requires checking its origin and stability. The extended documentation also explains that the attack schedule cannot exactly reproduce the original labels. The experiment uses the supplied labels. [Extended discussion of dataset problems](https://intrusion-detection.distrinet-research.be/WTMC2021/extended_doc.html)

## Splitting and leakage prevention

The 70/15/15 target refers to flow counts. Dividing five capture days into three days, one day and one day gives 60/20/20 by day count and different fractions by row count. Large indivisible groups can prevent an exact 70/15/15 split. Actual fractions and boundary losses must be reported.

The working approach is a chronological split with purging of groups that cross boundaries:

1. Read each capture's metadata. Check date formats, agreement with the filename, time ranges and `Flow Duration` units. Retain the original filename and row number for every example.
2. Build a conservative group key from the capture date, protocol and canonical endpoint pair `(IP, port)`. Canonicalization combines both directions. Repeated occurrences of the same key within a date belong to one group, including reused connections. Report the resulting group sizes.
3. Calculate each group's earliest flow start and latest flow end. Propose boundaries near 70% and 85% of cumulative row counts without using model quality or class labels to optimize them.
4. Remove whole groups that cross a boundary and leave an embargo between partitions. The initial embargo is 120 seconds, to be checked against actual durations and metadata. A 120-second timeout is documented for the original flow extraction. [Flow-construction documentation](https://intrusion-detection.distrinet-research.be/WTMC2021/extended_doc.html)
5. Refine boundaries using group sizes to approach 70/15/15. Report final fractions, deviations in percentage points and excluded row counts. Exact fractions cannot be confirmed before the data audit.
6. Save a fixed split manifest. For every pair of partitions, verify zero overlap of group keys and original records, and verify that time intervals respect the embargo. Report every attack subtype's support, including zeros.

This tests transfer over time to new groups defined by the chosen key. One capture file may contribute different time intervals to multiple partitions, so file and date overlaps are reported separately. Claims of zero overlap apply to the checked groups. Repeated laboratory conditions and shared scenarios remain limitations. The scikit-learn documentation explains why dependent examples should stay together and why group-based partitions can have different sizes. [Grouped data splitting](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

If available CSV files lack timestamps or identifiers, first obtain an appropriate dataset version and check its headers and provenance. Filenames can support splitting whole captures, but they do not establish connection independence within a file. Shuffling training-loader rows is allowed after Train has been fixed.

## Data audit and preprocessing

| Check | Records and decisions |
| --- | --- |
| Schema | File sizes, original and normalized column names, data types, inconsistent schemas and repeated headers |
| Classes | Counts and prevalence of BENIGN and each attack subtype before and after every stage |
| Invalid values | Separate counts of NaN, `+Inf`, `-Inf`, conversion failures and affected rows for each column |
| Duplicate records | Check full original records including metadata; count confirmed copies once and keep an audit trail |
| Duplicate feature vectors | Count matching feature vectors and conflicting labels separately; different flows may share statistics, so review metadata before deciding what to remove |
| Constant columns | Count unique values and the dominant-value share; identify constant and fully missing columns using Train only |
| Near-constant columns | Initially flag a dominant-value share of at least 99.9% on Train; justify any removal per column |
| Duplicate columns | Compare values, including a possible `Fwd Header Length.1`, and document the retained copy |
| Identifiers | Exclude Flow ID, IP addresses, ports, timestamp, capture filename, group key and row number from model inputs; retain them as metadata |
| Other features | Record a decision and reason for each feature; use Train to examine group distributions and unusually strong associations with the target |

After fixing the partitions, replace infinities with missing values and fit median imputation and `RobustScaler` on Train. Apply the same transform, column order and feature selection to other partitions. If protocol is retained, encode it categorically in the shared pipeline. All models use the same prepared matrix. Class weights are calculated from Train. This was the initial scaling proposal; the implemented pipeline uses StandardScaler, as documented in [README.md](../README.md). [Preventing preprocessing leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

Removing identifiers alone does not resolve laboratory-setting shortcuts. Plan a small additional Train/Validation analysis for suspicious duration features and counters, with a justified exclusion of a feature family. Fix the final main feature set before Test evaluation.

## Models and tuning budget

| Model | Initial configuration | Validation tuning |
| --- | --- | --- |
| Logistic Regression | L2, `class_weight='balanced'`, convergence checks | `C` in `0.01, 0.1, 1, 10` |
| HistGradientBoosting | `class_weight='balanced'`, `early_stopping=False`, 200 iterations, learning rate 0.1 | Six combinations of `max_leaf_nodes` in `15, 31, 63` and `min_samples_leaf` in `20, 100` |
| PyTorch MLP | Hidden widths `128, 128, 64`, GELU, LayerNorm, Dropout 0.2, a residual connection between width-128 blocks and one output logit | Four combinations of `lr` in `0.0003, 0.001` and `weight_decay` in `0.0001, 0.01` |

HistGradientBoosting is the selected ensemble allowed by the assignment. It supports class weights and internal early stopping, which may allocate another validation subset from Train under its automatic setting. Disable that mechanism to keep the protocol explicit and evaluate fixed candidates on the shared Validation partition. [HistGradientBoostingClassifier API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)

For the MLP, use AdamW and `BCEWithLogitsLoss` with `pos_weight = N_benign_train / N_attack_train`. Pass logits to the loss and apply sigmoid when producing final scores. Start with batches of 512, at most 100 epochs and patience 10 based on Validation AP. Save and restore the best checkpoint. These budgets are initial protocol choices. [Loss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)

Tune with seed 42 and the same data partitions. After hyperparameter selection, train final models with seeds `42, 1024, 2026`. For the MLP, these are three independent training runs. Repeat the baselines for a reproducible comparison and acknowledge possible zero score variation for deterministic algorithms. Save library versions, seeds and configurations. PyTorch documents reproducibility limits across versions and devices. [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Metrics and operating threshold

The main ranking metric is ATTACK Average Precision from `average_precision_score`, explicitly labeled `PR-AUC (AP)` in the planned comparison. Also calculate trapezoidal precision-recall area under a separate name to avoid ambiguity: the two summaries can differ. [AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

Select each fitted model's operating threshold on Validation. The initial false positive rate budget is FPR at most 1%, then maximize Recall among feasible thresholds. Break equal-Recall ties using lower FPR, then a higher threshold. Consider unique scores and the boundary decision that raises no alerts. If the constraint is feasible only at zero Recall, report that outcome.

The 1% budget is a chosen starting point, not an instructor requirement. It allows up to 10 false alerts per 1,000 normal Validation flows. Actual Test FPR may differ. Fix thresholds before evaluating Test and the stress slice. Threshold tuning and probability calibration are separate procedures. [Decision threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)

For each seed, save AP, trapezoidal PR-AUC, ATTACK Precision and Recall, Macro F1 and Weighted F1 over both classes, FPR, TP/FP/TN/FN and class support. Report the mean and sample standard deviation across seeds. Explain undefined metrics when a slice lacks a required true class or predicted attacks. Report each original attack subtype's Recall with its support, marking subtypes absent from Test explicitly.

## Changed traffic and error analysis

The main additional stress test selects Test flows with original finite `Flow Packets/s` above Train's 95th percentile before scaling. Fix the rate cutoff using Train. Use the remaining eligible Test flows as a comparison slice. Check BENIGN and ATTACK support, attack prevalence, group counts and original attack subtypes in both slices. Report limitations and available metrics when support is insufficient. Always evaluate the full Test partition as well.

Compare all models on each slice using the same fitted weights and selected thresholds. Show changes in Recall, FPR and AP together with attack prevalence. Differences in AP also depend on class composition. This experiment tests transfer to high-rate traffic within this dataset. Robustness to a new attack subtype would require a separate scenario reserved in advance.

Error analysis should include at least three actual Test rows with identifiers, original labels, scores from all three models and features in their original units. Planned cases are a missed attack from a less-supported subtype, a BENIGN false alert and an MLP/tree disagreement. Select cases from observed errors. Interpret them using Train distributions, comparable examples and decision boundaries. Feature-based explanations are interpretations; one row cannot establish causality.

## Compute and reproducibility

The initial local environment check found Windows, Python 3.13.15, 16 logical CPUs, about 15.87 GiB RAM and an NVIDIA GeForce GTX 1650 Ti with 4,096 MiB VRAM. About 4.31 GiB RAM was free at that time. The available Python environment lacked PyTorch, scikit-learn, pandas, NumPy, matplotlib and Jupyter. Package compatibility with Python, the driver and GPU needed verification during environment setup.

For 3 million rows and 80 features, one dense float32 matrix occupies about 0.96 GB in decimal units, excluding metadata, DataFrames and intermediate copies. Plan chunked reading, compact types and sequential model runs. This estimates matrix memory only; training time and peak memory had not yet been measured.

The first trial should use a reproducible temporal or group subset with a manifest. Choose the main sample size using measured memory and runtime. If a subset is used for submission, document the exact selection rule, covered captures and class distributions. Distinguish cleaning statistics for the full source archive from those for the selected sample.

Measure the main latency comparison on CPU for all models using the same CPU thread count and batches of 1,000 flows. After warm-up, perform 30 repetitions and report the median and spread. Measure common feature preprocessing separately. Train the MLP on GPU if compatible and identify the device in the training-time table. GPU timing requires synchronization. [PyTorch benchmarking guidance](https://docs.pytorch.org/docs/stable/benchmark_utils.html)

Report hyperparameter-search time separately from one final fit. Count MLP parameters with `requires_grad=True`. Save partitions, features and thresholds with the results.

## Expected implementation deliverables

| Assignment section | Evidence to produce |
| --- | --- |
| A, 7 points | EDA tables, cleaning log, a decision for each feature, split manifest and fractions, overlap checks and train-only preprocessing |
| B, 5 points | Logistic Regression and HistGradientBoosting on shared data, tuning candidates and Validation scores, training time and inference latency |
| C, 7 points | Custom `nn.Module`, justified architecture, loss weights, AdamW, early stopping with restoration, learning curves and threshold selection |
| D, 6 points | At least three seeds, mean +/- SD, required metrics and compute costs, stress slice, confusion matrices and three analyzed examples |

The main deliverable is a Jupyter notebook with explanations, tables, figures and conclusions for an individual defence in English. Configuration, manifests, checkpoints and saved results support reproducibility. Disclose borrowed methods and actual AI assistance according to the assignment requirements.

The planned implementation order starts with archive acquisition and verification, followed by EDA and splitting, preprocessing and classical models, MLP and threshold tuning, final seeds and Test evaluation, then the stress slice and error analysis. At the planning stage, exact 70/15/15 fractions, group sizes, missing values, duplicates, rare-attack support and high-rate slice suitability were still unconfirmed. The data stage was intended to resolve these questions; consult the completed audit and [reports/RESULTS.md](../reports/RESULTS.md) for the observed outcome.
