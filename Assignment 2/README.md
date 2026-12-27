# Operation Night Shift

Assignment 2 for Deep Learning for Cybersecurity. Ramazan Ersainov and Mansur Rashid, CS2409.

We compare a character CNN with a character TF-IDF logistic regression baseline for phishing URL strings. The second case compares a packed GRU with an event-count logistic regression baseline for HDFS block anomalies. This assignment is separate from the mouse-dynamics project and Assignment 1.

All URL handling is offline. The code does not open or resolve dataset or red-team URLs. A score is a model output, not a calibrated probability.

## Folder contents

| Location | Contents |
| --- | --- |
| `notebooks/` | Five notebooks, in execution order, with recorded outputs |
| `detectors/` | The exact preparation, training, evaluation and inference functions used by the notebooks |
| `models/` | Final neural checkpoints, both baselines and Validation thresholds |
| `results/` | Measured metrics, learning curves, audits and scored handover CSVs |
| `examples/hdfs_20.csv` | Twenty random held-out HDFS blocks, sampled with seed 42 |
| `redteam_urls.csv` | Ten manually constructed fictional URL strings |
| `predict.py` | CSV inference without training or source datasets |
| `run.py` | Download and experiment stages |
| `data/` | Local source files and prepared splits, excluded from Git and submission ZIP |

## Environment

The reference run uses Python 3.13 on Windows, CPU, four threads and seed 42. Exact package versions are in `requirements.txt`; actual runtime versions are recorded in `results/environment.json` after handover.

```powershell
cd "C:\Users\Chach\Documents\GitHub\DL-for-CA-in-Web-App-using-mouse-dynamics\Assignment 2"
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the following commands using this environment's Python. Jupyter notebooks can be opened in VS Code with the Python and Jupyter extensions. Select the same environment as the notebook kernel.

## Show the saved models immediately

No dataset download or retraining is needed for these commands once all four final model files are present:

```powershell
python predict.py --input redteam_urls.csv --output results/redteam_cli_scored.csv
python predict.py --input examples/hdfs_20.csv --output results/hdfs_20_scored.csv
```

Input must contain exactly one of `url` or `events`. Event sequences accept `E5 E22 E5`, `[E5,E22,E5]` or integer IDs such as `[5,22,5]`. Extra input columns and row order are preserved. The output appends `score` and `alert`. Index 0 is padding and 1 is unknown. An empty field or conflicting schema produces an error.

The default models are CNN for `url` and GRU for `events`. Use `--model tfidf` or `--model counts` to run the corresponding baseline. For an instructor-provided casepack, pass its CSV path to the same command. No hidden casepack or hidden-case results are included in this submission.

## Get the source data

```powershell
python run.py download-urls
python run.py download-hdfs
```

Sources:

- [PhiUSIIL, UCI dataset 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). Use only `URL`, `Domain` and `label`. Source label 1 means legitimate, so the experiment uses `1 - label`.
- [HDFS_v1, Loghub](https://github.com/logpai/loghub/tree/master/HDFS), distributed in [HDFS_v1.zip on Zenodo](https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1). The code uses the published preprocessed block traces and labels, not the 2,000-line GitHub demonstration.

If the network blocks downloading, save `phiusiil.zip` or `HDFS_v1.zip` in `data/raw/` and run the download stage again. Existing archives are extracted locally. Alternatively, put the extracted files at these exact locations:

| File | Local destination |
| --- | --- |
| `PhiUSIIL_Phishing_URL_Dataset.csv` | `data/raw/` |
| `Event_traces.csv` | `data/raw/hdfs/` |
| `anomaly_label.csv` | `data/raw/hdfs/` |
| `HDFS.log_templates.csv` | `data/raw/hdfs/` |

Use the dataset authors' research-use and attribution terms. Source datasets are deliberately excluded from the submission ZIP.

## Reproduce the experiment

Open and execute the notebooks in this order:

1. `01_urls_baseline.ipynb`: data checks, grouped split, TF-IDF tuning and formatting diagnostic.
2. `02_char_cnn.ipynb`: CNN training, early stopping, fixed thresholds and final URL Test evaluation.
3. `03_redteam.ipynb`: ten fictional URL attempts with the frozen CNN.
4. `04_hdfs_rnn.ipynb`: stratified 150,000-block sample, count baseline, packed GRU, unseen-sequence and order tests, error examples.
5. `05_handover.ipynb`: actual CLI predictions, operational forecasts and integrity checks.

The equivalent experiment stages are:

```powershell
python run.py urls
python run.py cnn
python run.py redteam
python run.py hdfs
python run.py handover
python run.py check
```

Preparation, training and final evaluation reuse saved results if they exist. This keeps a repeated demonstration from silently training another model or selecting against Test. To perform a genuinely fresh reproduction, extract the submission into a new directory, remove the copied `models/` and `results/` there, download the data, and run the notebooks in order. Never compare multiple reruns and keep the best Test result.

The URL split groups the canonical `Domain` field, with approximately 70/15/15 of groups; row proportions can differ. HDFS uses a stratified 150,000-block sample and a stratified 70/15/15 split by unique BlockId. Repeated sequences remain in the data, and a separate unseen-sequence slice is reported. All vocabularies and maximum lengths come from Train; thresholds and early stopping use Validation.

PR-AUC means trapezoidal area under the precision-recall curve throughout. Average precision is also saved separately. FPR is `FP / (FP + TN)` and is distinct from the proportion of alerts that are false.

## What the results can support

The URL formatting diagnostic and fictional red team test whether excellent within-dataset scores survive simple changes in appearance. The HDFS shuffle control separates order sensitivity from event-count information; its retained-prefix variant also controls for truncation. These are benchmark experiments, not evidence of deployment readiness.

The assignment also requires a contribution and commit-hash appendix. That section is left for the team's confirmed contribution record; no student actions or commits are invented.

After completing all five notebooks and the final report, run `python package_submission.py`. The packager checks notebook execution and errors, required outputs, the 50 MB model limit and ZIP integrity. It writes `DLC_A2_Ersainov_Rashid.zip` with a SHA-256 file manifest. It excludes source datasets, local environments and hidden casepacks. The packager refuses to create a ZIP while required deliverables are missing.
