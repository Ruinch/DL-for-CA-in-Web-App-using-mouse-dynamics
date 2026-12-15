# DLC Assignment 1

**Rashid Mansur and Ersainov Ramazan, CS2409**

Binary BENIGN/ATTACK detection on CIC-IDS2017 using Logistic Regression, Histogram Gradient Boosting and a residual PyTorch MLP. Each model was fitted with three seeds on the same chronological split.

- [Submission notebook](notebooks/Assignment1_Submission.ipynb)
- [PDF report](reports/Assignment1_Report.pdf)
- [Editable report source](reports/Assignment1_Report.md)

## Run the saved models

From the repository root:

```bash
cd "assignment 1"
python scripts/check_submission.py
python -m pip install -r config/requirements-review.txt
python run.py verify
python run.py predict --input examples/flows.csv --output review/predictions.csv
```

For the ZIP, enter its extracted `assignment1` folder instead. Use Python 3.13. Install the review dependencies in the same kernel when running the submission notebook.

`verify` loads all nine fitted models and checks their predictions, thresholds and Test-slice metrics without retraining or downloading the raw dataset. `predict` processes twelve actual held-out example flows. Their original labels are in `examples/flows_expected.csv`. New output is written to `review/`.

## Train from scratch

```bash
python -m pip install -r requirements.txt
python scripts/check_pipeline.py
python run.py all
```

The optional pipeline check tests preprocessing, splitting, threshold selection and checkpoint restoration on small artificial inputs. These inputs are not used in the benchmark. For Colab, open `notebooks/Assignment1_Colab.ipynb` and upload the submission ZIP when prompted.

The dataset is [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), downloaded from a pinned [Hugging Face mirror](https://huggingface.co/datasets/Mireu-Lab/CIC-IDS). The downloader verifies SHA-256; the exact URL, revision and CSV hashes are saved with the experiment. New runs are created in `results/`.

## Folder contents

| Folder | Contents |
| --- | --- |
| `notebooks/` | Submission notebook and Colab training notebook |
| `reports/` | Report PDF, editable Markdown source, logo and bundle status |
| `dlc/` | Data preparation, models, training, evaluation and prediction code |
| `config/` | Experiment settings and dependency versions |
| `artifacts/` | Fitted models, preprocessing, review matrices, original source snapshot and saved results |
| `examples/` | Example flow CSV and its labels |
| `scripts/` | Pipeline check, report build and ZIP packaging |

The historical source snapshot and hashes in `artifacts/` are retained to verify the original run. `.gitattributes` preserves artifact bytes on Windows. Generated downloads, new training runs, review output, environments and ZIPs are excluded from Git.

## Build the submission ZIP

```bash
python -m pip install -r config/requirements-build.txt
python scripts/prepare_submission.py
```

This updates the report PDF and notebook setup cells, checks the required files and creates `dist/assignment1_submission.zip`. A current PDF is reused. After changing the report, rebuild the bundle so its source and delivery hashes match.

To submit a different trained run, first review its results and update the report and notebook discussion. Then run `python run.py review-data --download --run results/RUN_ID` and `python scripts/prepare_submission.py --run results/RUN_ID`.
