# Assignment 1 run status

Run ID: `20261211T191430595003Z`.

The original experiment completed in Colab with a T4 for the MLP and CPU for the baselines. Its weights and results have been recovered into [the submitted run](../artifacts/runs/20261211T191430595003Z/). The original [Colab notebook](https://colab.research.google.com/drive/1GXlbSABClujJduqlUHKiEysyXsd9cZJq) is supplemental; the local submission contains the files needed for review.

Completed in the original experiment:

- All nine regression checks passed.
- Pinned raw archive SHA-256 and individual CSV provenance were recorded.
- Full audit: 2,830,743 labeled flows. Reproducible sample: 425,561 flows.
- After chronological boundary purging: 278,969 Train, 58,319 Validation and 61,307 Test flows. Group and original-record overlaps are zero.
- All three models completed seeds 42, 1024 and 2026.
- Timing-feature ablation, held-out metrics, rate slices, six figures and three observed error cases completed.
- Mean Test AP: Logistic Regression 0.959587, MLP 0.942383, tree 0.940912. See [RESULTS.md](RESULTS.md) for the severe threshold and temporal-shift limitations.

For the submission, all 15 historical source hashes match the recorded preparation manifest. The original model files, predictions, thresholds and result tables are retained. Review inputs are reconstructed from original source rows using the fitted preprocessor. Current review and packaging code is separate from the preserved historical source.

Run `python scripts/check_submission.py` for current integrity and saved-verification status, or `python run.py verify` to repeat inference. The machine-readable hand-in check is [SUBMISSION_STATUS.json](SUBMISSION_STATUS.json). Installation and rerun instructions are in [REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md).

The project is prepared locally. Packaging performs no commit, push, publication or deployment.
