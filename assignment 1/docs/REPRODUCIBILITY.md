# Reproducing and reviewing Assignment 1

Run commands from `assignment1/`. The submitted run is selected by `artifacts/current.json`.
Python 3.13 is the recorded environment. A CPU is sufficient to review the fitted models.

## Review without training or downloading the dataset

1. Open `notebooks/Assignment1_Review.ipynb` to inspect the recorded tables, six figures and observed errors. Embedded outputs come from saved experiment files; this notebook is not presented as the original training execution log.
2. Check file completeness and SHA-256 integrity using only Python's standard library:

```bash
python scripts/check_submission.py
```

3. Create a virtual environment, activate it, and install the review dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r config/requirements-review.txt
python run.py verify
```

Verification loads all nine fitted models on CPU. It recomputes predictions for 58,319 Validation and 61,307 Test flows, checks the Validation threshold selection, and compares decisions and metrics for the full Test set and both packet-rate slices. Floating-point scores use an absolute and relative tolerance of 1e-5; Test decisions must match exactly. This allows float32 CPU differences across hardware; the observed maximum MLP score difference in the submission check was 2.39e-6. No fitting or model training takes place. New verification output is written to `review/<run_id>/`.

The bundle includes the prepared Validation and Test matrices, fitted imputer/scaler, raw-rate slice metadata, original saved predictions, selected thresholds, and the first successful verification record in `artifacts/runs/<run_id>/reproduction/`.

## Run predictions on a small example

```bash
python run.py predict --input examples/flows.csv --output review/example_predictions.csv
python run.py predict --input examples/flows.csv --model tree --seed 1024 --output review/tree_predictions.csv
python run.py predict --input examples/flows.csv --model mlp --seed 2026 --output review/mlp_predictions.csv
```

The default model is Logistic Regression, seed 42. The example contains actual held-out flow statistics, including the three discussed error cases. `examples/flows_expected.csv` identifies the original rows and labels. Predictions contain scores, the saved model threshold and BENIGN/ATTACK decisions. Scores are not claimed to be calibrated probabilities.

New CSVs must use CICFlowMeter-style columns, with whitespace-trimmed names matching the example and a `Protocol` column. Identifier, IP, port, timestamp and label fields are unnecessary. This program classifies completed flow statistics; it does not capture packets or provide live web authentication.

## Train a new experiment

```bash
python -m pip install -r requirements.txt
python -m tests.checks
python -m unittest tests.test_artifacts -v
python run.py all
```

`notebooks/Assignment1_Colab.ipynb` provides the same stages for Colab. Build its upload archive with `python scripts/package.py`. Upload that archive through Colab's Files panel or the notebook's first cell. A free GPU can reduce MLP training time; CPU execution also works. Training and the original dataset download require network access and more time than review.

The downloader uses a pinned mirror revision and verifies the original ZIP's SHA-256. Every source CSV has a recorded hash. Preparation creates a fresh `results/<run_id>/`; it does not replace the submitted run. The raw archive and training matrices are generated locally and excluded from Git.

To prepare another completed run for submission:

```bash
python run.py review-data --download --run results/REPLACE_WITH_RUN_ID
python scripts/prepare_submission.py --run results/REPLACE_WITH_RUN_ID
```

The first command reconstructs review inputs from the original CSV rows and the fitted preprocessing pipeline. It validates CSV hashes, original-record fingerprints and labels. It never refits preprocessing. The second copies the completed artifacts, verifies the fitted models, builds the review notebook and creates `dist/assignment1_submission.zip`. It uses no Git write operations and performs no deployment.

## Recorded environment and source

The original run used Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, PyTorch 2.14.1+cu130 and Matplotlib 3.10.0. `config/requirements-review.txt` pins the versions used in the successful review, including PyTorch 2.14.1 on CPU, Joblib 1.6.0 and threadpoolctl 3.8.0. The last two versions were not recorded during original training; these are verified review versions, not an invented historical lockfile. The review environment is recorded in `reproduction/environment.json` inside the submitted run.

The original training used a T4 for the MLP and CPU for the baselines. All reported inference profiling and the review verification use CPU. Retraining on a different device/library build can produce numerical differences; three seeds on one fixed split measure training variation, not uncertainty across independent datasets.

The saved `source/` directory matches all 15 source hashes in the original `prepared.json`. It preserves the code used before the folder reorganization. Current code adds review and packaging commands and uses `config/config.json`. The original checkpoints, thresholds, predictions and primary result tables are retained unchanged. `artifact_manifest.json` records every file in the submitted run. These hashes check consistency; they are not a digital signature or independent proof of experiment authorship.

## What belongs in Git

Commit the `assignment1/` project, including `artifacts/`, `examples/`, `notebooks/`, `reports/` and `docs/`. The fitted weights, preprocessing and review matrices are normal files included in this submission. Each required file is checked against the project's 50 MiB per-file limit.

`data/`, `results/`, `review/`, `dist/`, environments and caches are excluded by `.gitignore`. The ZIP is a convenient hand-in copy; Git receives its constituent project files. The repository's root README concerns a separate thesis topic. No deployment is required to grade this assignment.
