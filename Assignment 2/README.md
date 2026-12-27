# Operation Night Shift

Deep Learning in Cybersecurity - Assignment 2

Ramazan Ersainov  
Mansur Rashid  
CS-2409

We built two detectors: a character CNN for phishing URLs and a GRU for anomalous HDFS log sequences. We compared them with logistic regression using character TF-IDF and event counts. We also tested URL evasions, repeated log sequences and the effect of changing event order.

## Results

All models use seed 42. Model selection and thresholds use Validation; the final results below come from Test.

| Model | PR-AUC | F1 | FPR (%) |
| --- | ---: | ---: | ---: |
| URL TF-IDF + LR | 0.999478 | 0.998041 | 0.0199 |
| URL CNN | 0.999384 | 0.998311 | 0.0199 |
| HDFS event counts + LR | 0.928891 | 0.979136 | 0.1190 |
| HDFS GRU | 0.991156 | 0.977913 | 0.0549 |

PR-AUC is the trapezoidal area under the precision-recall curve. Average precision is saved separately. FPR is the share of normal examples incorrectly flagged.

The CNN only slightly improved URL F1. Five crafted phishing URLs bypassed it by placing the real hostname beyond its 75-character input window. Five legitimate-intent examples also triggered false alarms.

For the 858 HDFS Test sequences absent from Train, GRU PR-AUC was 0.967707, compared with 0.888110 for event counts. This slice contains 19.46% anomalies, compared with 2.93% in Test overall. Shuffling only the retained input events reduced GRU PR-AUC to 0.040422, showing that event order matters to the model.

## Setup and quick run

Run these commands from this folder. The reference environment is Python 3.13.15 on Windows, using CPU and four threads. Package versions are pinned in `requirements.txt`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The saved models can score both included CSV inputs without downloading the datasets or retraining:

```powershell
.\.venv\Scripts\python.exe predict.py --input redteam_urls.csv --output results/redteam_cli_scored.csv
.\.venv\Scripts\python.exe predict.py --input examples/hdfs_20.csv --output results/hdfs_20_scored.csv
```

Input must have exactly one column named `url` or `events`. Other columns and row order are preserved. Event sequences can use `E5 E22 E5`, `[E5,E22,E5]` or `[5,22,5]`.

The output adds `score` from 0 to 1 and `alert` as 0 or 1. Alerts use the saved Validation threshold. Scores are not calibrated probabilities. The default models are CNN for URLs and GRU for events; `--model tfidf` and `--model counts` select the baselines.

URLs are processed as strings. The code never opens or resolves them.

## Data and reproduction

The URL data come from [PhiUSIIL, UCI dataset 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). We use `URL`, `Domain` and `label`, and invert the source label so phishing is 1. Domains are split into approximately 70/15/15 groups with no overlap.

The log data come from [Loghub HDFS_v1](https://github.com/logpai/loghub/tree/master/HDFS), distributed in [HDFS_v1.zip](https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1). We join the published labels by `BlockId`, map Normal to 0 and Anomaly to 1, and take a stratified sample of 150,000 blocks. The stratified 70/15/15 split shares no block IDs. Repeated sequences remain in the sample and are checked separately.

```powershell
.\.venv\Scripts\python.exe run.py download-urls
.\.venv\Scripts\python.exe run.py download-hdfs
```

If downloading fails, place `phiusiil.zip` or `HDFS_v1.zip` in `data/raw/` and rerun the corresponding command. It will extract the required files locally. Extracted CSVs can also be placed directly at these paths:

| File | Path |
| --- | --- |
| PhiUSIIL URL data | `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` |
| HDFS event sequences | `data/raw/hdfs/Event_traces.csv` |
| HDFS block labels | `data/raw/hdfs/anomaly_label.csv` |
| HDFS event templates | `data/raw/hdfs/HDFS.log_templates.csv` |

Use the dataset authors' attribution and research-use terms. The original datasets are excluded from the repository and submission ZIP.

Open the notebooks in order and select the `.venv` Python environment as the kernel:

| Notebook | Contents |
| --- | --- |
| `01_urls_baseline.ipynb` | URL statistics, domain split, TF-IDF and formatting check |
| `02_char_cnn.ipynb` | CNN training, learning curves and Test comparison |
| `03_redteam.ipynb` | Five evasions, five false alarms and controlled checks |
| `04_hdfs_rnn.ipynb` | Count baseline, GRU, unseen sequences, order test and error examples |
| `05_handover.ipynb` | CSV inference, workload forecasts, CISO brief and integrity checks |

All five notebooks contain recorded outputs. The same stages can be run from the command line:

```powershell
.\.venv\Scripts\python.exe run.py urls
.\.venv\Scripts\python.exe run.py cnn
.\.venv\Scripts\python.exe run.py redteam
.\.venv\Scripts\python.exe run.py hdfs
.\.venv\Scripts\python.exe run.py handover
.\.venv\Scripts\python.exe run.py check
```

Reruns reuse saved models and results. For a fresh training run, use a separate copy without `models/`, `results/` or `data/prepared/`, download the data and follow the notebook order. Vocabularies and input lengths are learned from Train; early stopping and thresholds use Validation.

## Files and submission

| Location | Purpose |
| --- | --- |
| `detectors/` | Data preparation, training, evaluation and inference code |
| `models/` | CNN and GRU checkpoints, both baselines and thresholds |
| `results/` | Metrics, training histories, audits and scored CSVs |
| `examples/hdfs_20.csv` | Twenty random Test blocks for the command-line example |
| `redteam_urls.csv` | Ten fictional URL test cases |

The small CSV examples and results are needed to run the saved models and display the recorded experiment. The full datasets stay in `data/`. Plots and screenshots are embedded in the notebooks and PDF; runtime plot files use the system temporary folder.

Create the local Moodle archive with:

```powershell
.\.venv\Scripts\python.exe package_submission.py
```

This produces `DLC_A2_Ersainov_Rashid.zip` with the report, notebooks, code, models and saved results. The packager checks required files, notebook execution, the 50 MB model limit and archive integrity. It excludes datasets and standalone images.

The PDF has five main pages and Appendix A. Appendix B, covering contributions, commit references and AI disclosure, is still pending. The ZIP and PDF remain local Moodle files and are listed in `.gitignore`, along with datasets, the environment and standalone images.
