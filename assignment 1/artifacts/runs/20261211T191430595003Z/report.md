# CIC-IDS2017 benchmark report

This report was generated from completed runs. The largest mean Test AP was obtained by Logistic regression (0.9596). Models were selected using Validation AP.

## Data and protocol

The full archive audit counted 2,830,743 labeled rows. A seeded group sample retained 425,561 usable, deduplicated rows before boundary purging. The nominal group inclusion probability was 15%. Actual split fractions are {'train': 0.6998808314203641, 'validation': 0.14631141885874133, 'test': 0.15380774972089464}. Purging excluded 26,966 rows. The input contains 69 prepared features.

The target is binary BENIGN/ATTACK. The original attack subtype is preserved. Training, validation and test groups have zero verified connection-group and record overlap. Shared capture files, class supports and clock assumptions are documented in the audit files.

## Test comparison

Mean ± sample standard deviation across three seeds. AP is the primary PR summary. The separate trapezoidal area is available in benchmark_summary.csv. Inference uses CPU for every model. Training device is recorded per seed.

| model    | ap              | precision       | recall          | macro_f1        | weighted_f1     | fpr             | train_seconds      | inference_ms_per_1000   |
|:---------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|:-------------------|:------------------------|
| logistic | 0.9596 ± 0.0000 | 0.9780 ± 0.0000 | 0.5287 ± 0.0000 | 0.6599 ± 0.0000 | 0.6705 ± 0.0000 | 0.0277 ± 0.0000 | 4.9376 ± 0.5246    | 0.4711 ± 0.0396         |
| mlp      | 0.9424 ± 0.0104 | 0.9998 ± 0.0003 | 0.1116 ± 0.0621 | 0.3445 ± 0.0596 | 0.2857 ± 0.0765 | 0.0000 ± 0.0000 | 120.9933 ± 10.0213 | 4.1506 ± 1.9715         |
| tree     | 0.9409 ± 0.0152 | 0.9972 ± 0.0007 | 0.1230 ± 0.0375 | 0.3562 ± 0.0346 | 0.3009 ± 0.0441 | 0.0008 ± 0.0001 | 22.1191 ± 0.3515   | 13.7211 ± 0.2977        |

## Shift and errors

The high-rate slice uses a packet-rate cutoff fitted at the 95th percentile of Train. We retain each model's original threshold and weights. Figures and shift_definition.json show slice support and attack prevalence, which also affects AP.

Logistic regression

| slice         |       ap |   recall |       fpr |
|:--------------|---------:|---------:|----------:|
| full_test     | 0.959587 | 0.528738 | 0.0277416 |
| high_rate     | 0.297111 | 0        | 0         |
| ordinary_rate | 0.963093 | 0.531107 | 0.0289666 |

Histogram boosting

| slice         |       ap |   recall |         fpr |
|:--------------|---------:|---------:|------------:|
| full_test     | 0.940912 | 0.122974 | 0.00077814  |
| high_rate     | 0.424587 | 0        | 0.00400534  |
| ordinary_rate | 0.944092 | 0.123585 | 0.000642443 |

Residual MLP

| slice         |       ap |   recall |         fpr |
|:--------------|---------:|---------:|------------:|
| full_test     | 0.942383 | 0.111634 | 1.80963e-05 |
| high_rate     | 0.537941 | 0        | 0           |
| ordinary_rate | 0.945218 | 0.112189 | 1.88954e-05 |

The error analysis contains 3 distinct observed cases. See error_analysis.md and the accompanying original feature values.

## Limits and interpretation

Group sampling can remove rare subtypes, chronological evaluation changes attack support, and all data come from one historical laboratory environment. The metadata clock repair is a documented assumption. Three-seed variation measures training randomness on one fixed split. It does not measure uncertainty across independent real-world networks. Binary weighting does not equalize individual attack subtypes. Feature-vector coincidences are reported separately from connection overlap. A strong validation/test score alone cannot establish real deployment performance.

## Attribution

Dataset authors: Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, ICISSP 2018. See REFERENCES.md for data provenance and methodological sources. Generative AI assisted the implementation and explanatory drafts. The student should inspect the saved runs, check the cases and record their verified contributions before submission.
