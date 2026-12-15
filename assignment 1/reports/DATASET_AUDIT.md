# CIC-IDS2017 Dataset Quality Report

**Review date:** 15 December 2026  
**Source archive:** `GeneratedLabelledFlows.zip`  
**Archive SHA-256:** `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a`

## 1. Executive assessment

CIC-IDS2017 is suitable for a controlled coursework benchmark and for demonstrating a leakage-aware preprocessing and evaluation pipeline. It is not a balanced or deployment-representative dataset. The labels are strongly imbalanced, attack types are tied to capture days, several fields contain invalid numeric values, and timestamp interpretation needs an explicit assumption.

The repository's Part A implementation covers the required audit, leakage-field removal, chronological group split, split-overlap checks, and train-only fitting of imputation and scaling. The recorded split has no connection-group or exact-record overlap between partitions. The data audit also records class counts, missing values, infinities, constants, duplicate records, and feature decisions.

**Part A status:** implementation and saved analysis are complete. The whole assignment is not yet a formal hand-in: the course rubric requires a final PDF with a title page and student names/IDs, and no such PDF is present in the repository. The current machine's submission checker also reports hash differences because this Windows checkout converts line endings; Git object hashes match the saved manifest, so this is a checker portability issue rather than evidence of damaged artifacts.

## 2. Source and structure

The archive contains eight CSV files from five capture days, Monday through Friday, 3–7 July 2017. After expansion, the CSVs occupy 1,203,105,382 bytes. The official dataset description confirms that Monday contains benign traffic only and that attack scenarios occur on later days; that schedule is important when interpreting the labels and chronological evaluation ([CIC-IDS2017 official page](https://www.unb.ca/cic/datasets/ids-2017.html)).

The eight files contain 3,119,345 parsed rows and 85 columns. Of these rows, 288,602 are completely blank rows in the Thursday morning Web Attacks file. The remaining 2,830,743 rows have labels. There are no nonblank rows with a missing label.

The extracted archive has one directory entry and the expected eight CSVs. It contains no unrelated payload files. The directory name has a trailing space before the slash, which is an archive naming nuisance rather than extra data.

## 3. Class distribution

Counts below include labeled rows only. Percentages use 2,830,743 as the denominator.

| Label | Rows | Share |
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
| **Total** | **2,830,743** | **100.00000%** |

There are 557,646 attack flows (19.69963%) and 2,273,097 benign flows (80.30037%). BENIGN outnumbers Heartbleed by about 206,645 to 1. Rare-class metrics will be unstable, and an ordinary random split could put nearly all examples of a rare attack into only one partition.

## 4. Data quality findings

### Missing and non-finite values

The 288,602 fully blank rows account for 24,531,170 empty cells. Among the labeled, nonblank flows there are a further 1,358 missing cells, all in `Flow Bytes/s`. The audit found 4,376 positive infinities: 1,509 in `Flow Bytes/s` and 2,867 in `Flow Packets/s`. No negative infinities were found. These values should be converted to missing values before fitting an imputer; the repository does this.

### Duplicate and malformed columns

There are 203 exact duplicate labeled rows after the same label normalization used by the repository. An independent SHA-256-per-row check confirmed this count; none of those duplicate records spans multiple source files.

The raw header has 85 columns, and 70 header names have leading spaces. Trimming whitespace reveals a duplicate `Fwd Header Length` column at original positions 41 and 62; the two columns match for every row. Header normalization and explicit treatment of the duplicate column should remain documented so downstream feature names are unambiguous.

### Constant and near-constant features

Eight raw numeric features are constant:

`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, and `Bwd Avg Bulk Rate`.

At a 99.9% modal-value threshold, four additional features are near-constant: `Fwd URG Flags` (99.98887%), `RST Flag Count` (99.97577%), `CWE Flag Count` (99.98887%), and `ECE Flag Count` (99.97566%). These features may still carry signal, so their removal should be based on the assignment's stated rule and recorded feature audit, not an undocumented manual choice.

### Negative values and sentinel values

Negative values occur in fields that are normally nonnegative. Counts among labeled rows include 115 `Flow Duration`, 115 `Flow IAT Mean`, 115 `Flow IAT Max`, 2,891 `Flow IAT Min`, 17 `Fwd IAT Min`, 85 `Flow Bytes/s`, 115 `Flow Packets/s`, 35 `Fwd Header Length`, 22 `Bwd Header Length`, and 35 `min_seg_size_forward` values. The counts overlap because a row can have multiple negative fields. Some minima are extreme (for example, `Fwd Header Length` reaches -32,212,234,632), so these records need explicit treatment or sensitivity analysis before modeling.

`Init_Win_bytes_backward = -1` occurs 1,441,552 times and `Init_Win_bytes_forward = -1` occurs 1,001,189 times. These appear to be sentinel/unknown values and should not be treated as ordinary negative measurements without checking their meaning.

## 5. Leakage control and preprocessing

The flow identifier, source/destination IP addresses, ports, timestamp, and target label must not enter the model as ordinary predictors. The repository retains these only as audit/splitting metadata where needed, and records feature decisions. `Protocol` is retained and encoded as a categorical feature. The prepared model matrix has 69 features.

The pipeline replaces positive and negative infinity with missing values, then fits median imputation and standard scaling on Train only. Validation and Test use those fitted Train transforms. This avoids fitting preprocessing statistics on future partitions.

## 6. Chronological and group split

The saved run (`20261211T191430595003Z`) starts from a reproducible, deduplicated sample of 425,561 usable flows. It then applies chronological boundaries, canonical endpoint-pair/protocol/date connection groups, and a 120-second embargo; 26,966 records are purged at boundaries before the final split. Recorded partitions are:

| Partition | Flows | Connection groups | Attack prevalence |
| --- | ---: | ---: | ---: |
| Train | 278,969 | 120,296 | 14.4604% |
| Validation | 58,319 | 38,351 | 0.6173% |
| Test | 61,307 | 38,907 | 69.9545% |

Verified connection-group and original-record overlap is zero. The markedly different attack prevalence is expected from a chronological, capture-day split and should be treated as distribution shift, not balanced validation. The sample contains no Heartbleed, so performance on that label cannot be assessed. Timestamp strings lack AM/PM in some source files; the documented preparation assumes unmarked hours 1–7 mean 13–19 and applies this correction to 221,845 sampled flows. Conclusions therefore depend in part on that clock assumption.

## 7. Recommendations and conclusion

1. Keep the blank-row removal, header trimming, duplicate-column decision, label normalization, and exact-duplicate policy explicit in the data preparation record.
2. Preserve the current leakage exclusions and group/time split. Report the zero-overlap evidence and the attack-prevalence shift beside model metrics.
3. Treat infinities as missing before Train-only imputation. Investigate negative durations, rates, and header lengths; document whether affected records are corrected, excluded, or retained. Preserve the `-1` initial-window sentinels as a separate issue until their semantics are established.
4. Report per-class counts and support with metrics. Do not claim Heartbleed or other rare-class performance from this sample.
5. Limit conclusions to this 2017 laboratory capture and this chronological split. The results do not establish performance on current production networks.

Overall, this is a useful and sufficiently rich benchmark for Part A and a controlled binary classification exercise, provided its class imbalance, capture-day confounding, invalid values, and timestamp assumption are made visible. The repository already documents the core controls; the formal course submission still needs its rubric-formatted PDF and student identity details.
