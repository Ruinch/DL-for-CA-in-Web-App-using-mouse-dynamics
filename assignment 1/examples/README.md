# Example flow predictions

`flows.csv` contains 12 actual held-out CIC-IDS2017 flow records: the three discussed errors plus nine evenly spaced Test examples. These are demonstration inputs, not an independent benchmark. Source rows and original labels are listed in matching order in `flows_expected.csv`.

All identifier, IP, port, timestamp and target columns are removed from the input. The remaining fields are completed-flow statistics and `Protocol`. The fitted preprocessor selects the features retained during training.

From `assignment1/`, run:

```bash
python run.py predict --input examples/flows.csv --output review/example_predictions.csv
```

Each output row reports the score, saved threshold and prediction for the corresponding input row. Select another fitted model with `--model tree` or `--model mlp`, and another submitted seed with `--seed 1024` or `--seed 2026`.
