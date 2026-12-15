# Discussion of the completed experiment

Run ID: `20261211T191430595003Z`.
Notebook: [Assignment 1 in Colab](https://colab.research.google.com/drive/1GXlbSABClujJduqlUHKiEysyXsd9cZJq).

## Objective

We compare Logistic Regression, histogram gradient boosting and a residual MLP for binary BENIGN/ATTACK classification. All models use the same features and data split. Parameters and thresholds are selected on Validation; Test is used for the final comparison.

## Data actually used

The eight CSV files contain 2,830,743 labeled flows. The raw files contain 3,119,345 rows, including rows without a label. Those unlabeled rows cannot be counted as training examples. The audit found 203 duplicate original records.

A reproducible sample of whole connection groups retained 425,561 usable flows after deduplication. Splitting removed a further 26,966 flows to prevent groups from crossing chronological boundaries and to maintain a 120-second embargo.

| Partition | Flows | Connection groups | Attack prevalence |
| --- | ---: | ---: | ---: |
| Train | 278,969 | 120,296 | 14.4604% |
| Validation | 58,319 | 38,351 | 0.6173% |
| Test | 61,307 | 38,907 | 69.9545% |

Verified group and original-record overlaps between partitions are zero. One capture file can contribute separate time intervals to two partitions; the audit reports this separately.

The attack subtypes are distributed unevenly:

- Train contains DoS, FTP/SSH brute force, web attacks and two Infiltration flows.
- Validation contains 320 Bot and 40 PortScan flows.
- Test contains 19,113 DDoS and 23,774 PortScan flows.
- Heartbleed is absent from the group sample. We cannot draw conclusions about detecting this subtype.

This experiment tests transfer to later traffic with a different mix of attacks. It does not evaluate every subtype in all three partitions. Conclusions apply to this chronological split of the laboratory CIC-IDS2017 dataset.

## Interpreting metrics and thresholds

Average Precision (AP) measures how well the model ranks suspicious flows. The tables also store trapezoidal PR-AUC, which summarizes the curve differently and can produce a different value.

AP depends on positive-class prevalence. An approximate reference for an uninformative ranking is 0.00617 on Validation and 0.69954 on Test. A higher Test AP than Validation AP does not by itself show that the model improved.

The operating threshold maximizes Recall subject to FPR at most 1% on Validation. It is then fixed. Traffic changes on Test, so the observed Test FPR can exceed 1%. The validation constraint is not a guarantee about future traffic.

A sigmoid output after training with a weighted loss is not automatically a calibrated attack probability.

## Implementation checks

All nine regression checks passed in Colab using a T4 runtime. They cover connection direction grouping, chronological boundaries, train-only scaling, threshold selection and restoration of the best MLP checkpoint. These checks use artificial examples and do not measure attack detection quality.

Logistic Regression selected `C = 0.01` using Validation AP. Tuning AP was 0.011896 for C=0.01, 0.009836 for C=0.1, 0.008015 for C=1 and 0.007740 for C=10.

## Timestamp and reproducibility limitations

The documented clock interpretation was applied to 221,845 sampled flows: unmarked hours 1-7 were treated as daytime hours 13-19. The original timestamp strings were retained. This assumption limits the precision of chronological claims.

Three seeds measure training variation on one fixed split. They do not replace evaluation on independent networks or other time periods.

## Final results

All nine final runs completed: three models with seeds 42, 1024 and 2026. The run also completed the logistic timing-feature ablation, Test evaluation, high-rate slice analysis, figure generation and error-analysis report.

The numbers below are rounded from the recovered [primary summary CSV](../artifacts/runs/20261211T191430595003Z/benchmark_summary.csv). Full-precision per-seed results, weights and original error rows are included in the submitted artifacts.

| Model | Test AP, mean +/- SD | Precision | Recall | Macro-F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.959587 +/- 0.000000 | 0.977962 | 0.528738 | 0.659940 | 0.027742 |
| Residual MLP | 0.942383 +/- 0.010424 | 0.999831 | 0.111634 | 0.344529 | 0.000018 |
| Histogram Boosting | 0.940912 +/- 0.015202 | 0.997168 | 0.122974 | 0.356163 | 0.000778 |

Precision, Recall, F1 and FPR are also averaged across three seeds. In particular, mean F1 need not equal the F1 computed from mean Precision and Recall.

| Model | Final training time, seconds, mean +/- SD | CPU inference, ms per 1,000 prepared flows, mean +/- SD |
| --- | ---: | ---: |
| Logistic Regression | 4.937587 +/- 0.524611 | 0.471140 +/- 0.039552 |
| Residual MLP | 120.993305 +/- 10.021288 | 4.150561 +/- 1.971514 |
| Histogram Boosting | 22.119116 +/- 0.351453 | 13.721126 +/- 0.297709 |

Training time covers one final fit and excludes hyperparameter search. The MLP trained on T4, while the other models trained on CPU, so their training times reflect different devices. Inference was measured on CPU for every model. These inference times exclude building features from raw network traffic and the shared preprocessing step.

Histogram boosting selected `max_leaf_nodes=15` and `min_samples_leaf=100`. The MLP selected `learning_rate=0.001` and `weight_decay=0.01` and has 34,433 trainable parameters. For seed 42, the best checkpoint was from epoch 19; early stopping ended training after epoch 29.

### What the results mean

Logistic Regression achieved the highest mean Test AP and Macro-F1 in this experiment. At its fixed threshold, it detected about 52.9% of attacks while incorrectly flagging about 2.77% of normal flows. The 1% Validation FPR budget did not hold on Test.

The MLP had almost perfect Precision but detected only about 11.2% of attacks. It missed about 88.8% at the selected thresholds. High Precision means that its relatively few alerts were usually correct; it does not mean that it detected most attacks. High AP also does not replace checking the operating threshold.

Histogram boosting detected about 12.3% of attacks at an FPR of about 0.078%. The difference between its mean AP and the MLP's mean AP is not evidence of superiority: between-seed variation is larger than this difference, and independent chronological splits were not tested.

The zero metric variation for Logistic Regression reflects the same deterministic `lbfgs` solution on fixed data. Listing three seeds does not create independent datasets or estimate generalization uncertainty for this model.

### High-rate slice

The displayed `high_rate` slice contains 943 flows, including 194 attacks (20.57%). It selects finite `Flow Packets/s` values above Train's 95th percentile.

For Logistic Regression with seed 42, slice AP was 0.297111, Recall and FPR were zero, and Precision was undefined because the model raised no alerts. Undefined Precision must not be reported as 100%. Comparing slice AP with full Test AP also requires acknowledging that attack prevalence changed from 69.95% to 20.57%.

The primary CSV gives the following high-rate slice means over all three seeds:

| Model | Slice AP | Recall | FPR | False alerts per seed |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.297111 | 0 | 0 | 0 |
| Histogram Boosting | 0.424587 | 0 | 0.004005 | 3 |
| Residual MLP | 0.537941 | 0 | 0 | 0 |

All models missed all 194 slice attacks at their fixed thresholds. Tree raised three false alerts per seed; Logistic Regression and MLP raised none, so their Precision was undefined. Ranking AP alone would hide this operational failure. Full values are in [metrics_by_seed.csv](../artifacts/runs/20261211T191430595003Z/metrics_by_seed.csv).

### Three observed errors

These cases use seed 42 and the unchanged Validation-selected thresholds. Exact feature evidence and values are in [error_cases.csv](../artifacts/runs/20261211T191430595003Z/error_cases.csv) and [error_case_features.csv](../artifacts/runs/20261211T191430595003Z/error_case_features.csv).

1. **Missed DDoS flow, Test row 32,071.** MLP scored 0.996894, below its 0.999905 threshold, and tree also missed it. Logistic Regression detected it with score 0.999899 above threshold 0.957226. Packet length variance was about 4.57 million, near the 98th percentile of Train, contributing about +14.08 to the logistic logit. DDoS was absent from Train. This is the less-supported of the two Test attack subtypes, not a globally rare subtype.
2. **MLP false alarm, Test row 22,938.** The benign flow scored 0.999944, just above the MLP threshold. Both baselines classified it correctly. Its forward IAT standard deviation was about 25.6 million and it had an atypical timing profile relative to Train. The score-threshold comparison establishes the error; the feature context alone does not establish its cause in the MLP.
3. **Tree/MLP disagreement, Test row 653.** This benign flow had packet rate 5,050.5 packets/s, zero packet length variance and minimum forward segment size 32. Tree scored 0.870634 above threshold 0.692778, producing a false alarm. MLP and Logistic Regression stayed below their own thresholds. Different boundaries and operating points explain why model agreement cannot be assumed from a common feature set.

Logistic coefficient contributions explain the linear model only. Feature percentiles and distances provide descriptive context for other models, not causal explanations of their decisions.

### Included result files

The original completed archive was recovered and verified. [The submitted run](../artifacts/runs/20261211T191430595003Z/) includes all nine fitted models, thresholds, predictions, complete primary CSVs, audit/split metadata, six figures, error analysis and the historical source snapshot. All 15 source files match the SHA-256 values recorded during preparation.

Prepared Validation/Test inputs and examples are reconstructed from hash-verified original CSV rows using the saved fitted preprocessing. [REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md) explains CPU checkpoint verification without downloading the dataset or training again. The generated review notebook embeds these recorded results and identifies its provenance explicitly.

### Short defence answer

"On our fixed chronological split, logistic regression achieved the highest mean test AP, about 0.960. The MLP achieved about 0.942 AP, but its validation-selected threshold detected only about 11% of test attacks. This shows why ranking quality and thresholded detection quality must be evaluated separately. The attack prevalence and attack subtypes changed substantially between the partitions, so our conclusions are limited to this temporal-shift experiment."
