# Submitted experiment artifacts

`current.json` points to run `20261211T191430595003Z` in `runs/`.

| Location inside a run | Contents |
| --- | --- |
| `logistic/`, `tree/`, `mlp/` | Tuning records, three fitted models per family, thresholds, saved predictions and training metadata |
| `preprocessor.joblib`, `preprocessing.json` | Train-fitted preprocessing and feature order |
| `validation.npz`, `test.npz` | Prepared review inputs; no raw-data download needed to verify the fitted models |
| `review_metadata.csv.gz` | Source-row identity, labels and original packet rates for review slices |
| `split_manifest.csv.gz`, `*_audit.json` | Partition membership, original-record fingerprints, class support and independence checks |
| `benchmark_summary.csv`, `metrics_by_seed.csv` | Full primary results and per-seed slice metrics |
| `error_*.csv`, `error_analysis.md`, `figures/` | Observed errors and generated figures |
| `source/`, `prepared.json`, `environment.json` | Verified historical source snapshot, preparation hashes and recorded software environment |
| `review_input_provenance.json` | Reconstruction checks for review matrices against the original run |
| `reproduction/` | Successful checkpoint verification record and recomputed metrics |
| `artifact_manifest.json` | Complete file list with byte sizes and SHA-256 hashes |

The original completed Colab archive was recovered without retraining. `provenance.json` identifies its digest and source-snapshot verification. Review matrices and examples were reconstructed using hash-verified original source rows and the saved preprocessor. Primary experiment files are retained unchanged.

Run `python scripts/check_submission.py` from `assignment1/` for integrity checks, or `python run.py verify` to recompute predictions. See [the reproduction guide](../docs/REPRODUCIBILITY.md) for installation and limitations.
