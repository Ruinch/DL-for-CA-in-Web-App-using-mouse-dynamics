# Submission validation

Validated on 12 December 2026. Submitted run: `20261211T191430595003Z`.

| Check | Result |
| --- | --- |
| Original recovered results archive | ZIP CRC passed; SHA-256 matches `artifacts/provenance.json` |
| Historical source snapshot | All 15 files match the hashes recorded in `prepared.json` |
| Reconstructed Validation matrix | Exact original NPZ SHA-256 match; 58,319 flows |
| Reconstructed Test matrix | Exact original NPZ SHA-256 match; 61,307 flows |
| Pipeline regression checks | All nine passed on the fresh Colab CPU runtime |
| Submission integrity regression checks | All six passed locally and in Colab |
| Fitted model verification | All nine models passed without retraining |
| Test operating decisions | Zero mismatches for every model and seed |
| Validation-selected thresholds | All nine match within the stated numerical tolerance |
| Metrics | Full Test, high-rate and ordinary-rate slices verified for every model and seed: 27 rows |
| Example inference | 12 actual held-out rows processed successfully by each model family |
| Local submission checker | Ready; no missing files, changed hashes or ignored required artifacts |

The review used Python 3.13.18 and CPU PyTorch 2.14.1. Exact package versions and platform are recorded in [the review environment](../artifacts/runs/20261211T191430595003Z/reproduction/environment.json).

Logistic Regression and tree scores reproduced exactly. The maximum MLP score difference across CPU environments was 2.384185791015625e-6. Score comparison therefore uses absolute and relative tolerance 1e-5 for float32 computation. Threshold comparison uses 1e-6, Test decisions must match exactly, and reported metrics are compared within 1e-5. No checkpoint, threshold or original prediction was changed to pass the verification.

Evidence is saved in [checkpoint_checks.csv](../artifacts/runs/20261211T191430595003Z/reproduction/checkpoint_checks.csv), [recomputed_metrics.csv](../artifacts/runs/20261211T191430595003Z/reproduction/recomputed_metrics.csv) and [verification.json](../artifacts/runs/20261211T191430595003Z/reproduction/verification.json). Verification records the hashes of the evaluated inputs and checkpoints.

Commands executed successfully:

```bash
python -m tests.checks
python -m unittest tests.test_artifacts -v
python run.py review-data --download
python scripts/prepare_submission.py
python run.py predict --input examples/flows.csv --model logistic --output review/logistic_example_predictions.csv
python run.py predict --input examples/flows.csv --model tree --output review/tree_example_predictions.csv
python run.py predict --input examples/flows.csv --model mlp --output review/mlp_example_predictions.csv
python scripts/check_submission.py
```

The packaging command ran `python run.py verify` as a required check. These checks establish consistency and reproducibility of the submitted experiment. They do not remove the laboratory-data, timestamp, prevalence-shift or single-split limitations discussed in [RESULTS.md](RESULTS.md).
