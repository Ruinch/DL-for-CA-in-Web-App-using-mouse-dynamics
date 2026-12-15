# DLC Assignment 1

**Rashid Mansur and Ersainov Ramazan, CS2409**

Binary BENIGN/ATTACK classification on CIC-IDS2017 using Logistic Regression, Histogram Gradient Boosting and a residual PyTorch MLP, each trained with three seeds.

- [Report PDF](reports/Assignment1_Report.pdf)
- [Submission notebook](notebooks/Assignment1_Submission.ipynb)

## Run

Use Python 3.13. From the repository root:

```bash
cd "assignment 1"
python -m pip install -r requirements.txt
python run.py verify
python run.py predict --input examples/flows.csv --output review/predictions.csv
```

For the ZIP, enter its extracted `assignment1` folder instead. Install the same requirements in the kernel used for the notebook. `verify` checks all nine saved models on Validation and Test without retraining or downloading the dataset. The twelve example flows have their original labels in `examples/flows_expected.csv`.

## Retrain

```bash
python run.py all
```

Alternatively, open `notebooks/Assignment1_Colab.ipynb` and upload the submission ZIP. New experiments are saved to `results/`; the PDF describes the submitted run.

Dataset: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), using a pinned [Hugging Face mirror](https://huggingface.co/datasets/Mireu-Lab/CIC-IDS). The original archive and CSV hashes, split audit, fitted preprocessing, models and predictions are stored under `artifacts/`. Its historical source snapshot matches the recorded training-code hashes.

## Package

```bash
python package.py --check
python package.py
```

The ZIP is created at `dist/assignment1_submission.zip`. Packaging checks the files, notebooks and saved experiment directly; it does not create extra status files. Generated downloads, new runs, review output, environments and ZIPs are excluded from Git.
