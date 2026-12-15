# DLC Assignment 1

This project studies network attack detection on CIC-IDS2017. The main task is binary classification: `BENIGN` or `ATTACK`. The original attack subtype is kept for the data audit and error analysis.

## Start here

The submission includes the completed experiment and **all nine trained models**. Review does not require retraining or downloading CIC-IDS2017.

- Open [Assignment1_Review.ipynb](notebooks/Assignment1_Review.ipynb) for saved tables, six figures, model comparison and observed errors.
- Read [RESULTS.md](reports/RESULTS.md) for the findings and their limitations.
- Follow [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) to verify the fitted models or train a new experiment.
- Use [DEFENCE.md](docs/DEFENCE.md) for explanations of the protocol and practice answers.

Run commands from `assignment1/`:

```bash
python scripts/check_submission.py
python -m pip install -r config/requirements-review.txt
python run.py verify
python run.py predict --input examples/flows.csv --output review/example_predictions.csv
```

The first command checks completeness and SHA-256 hashes using standard Python. Verification recomputes Validation and Test predictions from the fitted weights on CPU, checks all nine models and compares the full Test and stress-slice metrics. Output goes into `review/`.

The review notebook embeds results generated from the saved experiment artifacts. It is clearly labelled as a review, with unset execution counts. [Assignment1_Colab.ipynb](notebooks/Assignment1_Colab.ipynb) runs a new experiment from scratch. Build its upload archive with `python scripts/package.py`, open the notebook in Colab and upload `dist/assignment1_project.zip` when prompted. The final cell packages the new run for review.

All Assignment 1 materials are inside `assignment1/`. The repository's root README describes a separate thesis project. This assignment runs locally or in Colab; no web deployment is needed.

## Folder guide

| Location | Contents |
| --- | --- |
| [artifacts/](artifacts/) | Submitted run: all fitted models, preprocessing, review inputs, predictions, primary CSVs, figures, hashes and historical source |
| [examples/](examples/) | Small held-out flow CSV and original labels for trying inference |
| [notebooks/](notebooks/) | Saved-results review notebook and Colab training notebook |
| [reports/](reports/) | Results discussion, run status and submission validation |
| [docs/](docs/) | Reproduction guide, defence notes, research, references and AI disclosure |
| [config/](config/) | Experiment settings and review dependency versions |
| [dlc/](dlc/) | Data preparation, training, evaluation, saved-model verification and CSV prediction |
| [tests/](tests/) | Regression checks for the data and model pipeline |
| [scripts/](scripts/) | Completeness checks, notebook generation and local ZIP packaging |
| `dist/` | Generated project and submission archives; excluded from Git |
| `data/`, `results/`, `review/` | Generated downloads, new training runs and verification output; excluded from Git |

`artifacts/` is included in Git together with the code and notebooks. It contains the fitted weights needed for assessment. Large raw downloads and regenerable training intermediates remain excluded. The full hand-in archive is `dist/assignment1_submission.zip`.

## Code structure

| File | Purpose |
| --- | --- |
| `config/config.json` | Sample fraction, seeds, false positive rate budget and training settings |
| `dlc/download.py`, `dlc/data.py` | Pinned dataset download, CSV audit and reproducible group sampling |
| `dlc/split.py` | Chronological boundaries, crossing-group purging and independence checks |
| `dlc/preprocessing.py` | Train-only feature decisions, median imputation and StandardScaler |
| `dlc/models/` | Logistic Regression, histogram boosting and residual MLP |
| `dlc/training.py`, `dlc/metrics.py` | Validation tuning, threshold selection, profiling and shared metrics |
| `dlc/evaluation.py`, `dlc/plots.py` | Comparison, stress slices, observed errors and figures |
| `dlc/replay.py`, `dlc/review.py` | Recover review inputs, verify fitted models and predict flow CSVs |
| `dlc/artifacts.py` | Saved-run resolution and integrity checks, using standard Python |
| `run.py` | CLI for training and review stages |
| `scripts/check_submission.py` | Validate completeness, hashes, source syntax and reproduction record |
| `scripts/prepare_submission.py` | Verify and package a completed run without publishing |
| `scripts/package.py` | Rebuild the Colab training notebook and upload archive |

## Evaluation protocol

The full source archive is audited. Training uses a default 15% sample of connection groups with sample seed 2026. A group combines both directions of the same endpoint pair `(IP, port)` and protocol within a capture date. Whole groups are selected by a seeded hash, so changing the CSV chunk size does not change the sample. This sample fits the Colab compute budget. Its actual size and class distribution are reported separately from the full archive audit.

Train, Validation and Test follow chronological order. The program searches for boundaries near a 70/15/15 split by flow count, purges groups that cross the boundaries and leaves a 120-second embargo. Indivisible groups can make the actual fractions differ from the targets. The audit reports these differences and the number of excluded rows. Execution stops for protocol review if the largest difference exceeds three percentage points.

Identifiers, IP addresses, ports and timestamps are kept as audit metadata. Models receive flow statistics and a categorical encoding of the protocol. Imputation medians, feature means and standard deviations are fitted on Train only. StandardScaler puts columns on comparable scales for Logistic Regression and the MLP. The preliminary research notes considered RobustScaler; the implemented choice is documented here and in `preprocessing.json`.

Hyperparameters are selected using Validation AP. The operating threshold maximizes Recall subject to Validation FPR at most 1%. This budget is an experimental choice, not a course requirement. Each threshold is fixed before Test evaluation. All three models are run with seeds 42, 1024 and 2026. A deterministic model may have zero variation in its scores across seeds.

## Run artifacts

Each preparation creates its own `results/<run_id>` directory. `results/current.json` points to the current experiment. The run directory stores the configuration, library versions, file and code hashes, data audit, split manifest, feature decisions and prepared matrices. Changes to hashed training code or configuration require a new preparation.

Each model has tuning records and separate `seed_42`, `seed_1024` and `seed_2026` directories. They contain model weights, the selected threshold, predictions, training time, CPU inference latency and metadata. The MLP also saves its best checkpoint and learning curve. Evaluation creates `benchmark_summary.csv`, `report.md`, `error_analysis.md`, tables of observed errors and a `figures` directory.

The submitted run is stored separately under `artifacts/runs/`, selected by `artifacts/current.json`. It includes a hash-verified historical source snapshot and the saved Validation/Test matrices for inference review. A completed Colab run is discussed in [reports/RESULTS.md](reports/RESULTS.md); [reports/RUN_STATUS.md](reports/RUN_STATUS.md) records its execution and verification status. Syntax checks and artificial regression examples alone do not measure detection quality on CIC-IDS2017.

## Limitations to explain

- Source CSV dates and AM/PM markers are ambiguous. The capture filename establishes the date, and unmarked hours 1-7 are interpreted as daytime hours 13-19. Original timestamps and repair counts are retained. Precise chronological conclusions depend on this assumption.
- Different partitions may contain disjoint intervals from the same capture file. Independence checks apply to the defined connection groups and original records. Laboratory conditions and scenarios remain shared.
- Group sampling and chronological splitting can remove rare attack subtypes. Tables explicitly show zero support.
- Duplicate checks use 64-bit row fingerprints. Hash collisions are very unlikely but possible.
- The high-rate slice uses original `Flow Packets/s` values above Train's 95th percentile. Slice attack prevalence differs and affects AP.
- BENIGN/ATTACK weighting handles binary imbalance. Rare subtypes within ATTACK can still be poorly represented.
- Training times identify the device used. Main inference latency is measured on CPU for all models. Common numerical preprocessing is timed separately.

Sources and the AI assistance disclosure are in [docs/REFERENCES.md](docs/REFERENCES.md) and [docs/AI_USAGE.md](docs/AI_USAGE.md).

## Terminal commands

Install `requirements.txt`, then run these commands from `assignment1`:

```bash
python -m tests.checks
python run.py download
python run.py prepare
python run.py logistic
python run.py tree
python run.py mlp
python run.py ablation
python run.py evaluate
```

`python run.py all` runs every stage. Rerunning an individual model repeats tuning but skips final seeds that are already complete. `python scripts/package.py` rebuilds the notebook and source archive.
