"""Small regression checks for leakage, thresholds and checkpoint restoration.

All inputs here are artificial. Their scores are never used as assignment results.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
import joblib

from dlc.common import settings
from dlc.data import canonical_group, parse_capture_time, read_and_audit
from dlc.metrics import classification_metrics, select_threshold
from dlc.models import mlp
from dlc.preprocessing import prepare_arrays
from dlc.split import split_flows


class ProtocolChecks(unittest.TestCase):
    def test_both_directions_have_same_group(self):
        frame = pd.DataFrame({"Source IP": ["1.1.1.1", "2.2.2.2"], "Source Port": ["10", "20"],
            "Destination IP": ["2.2.2.2", "1.1.1.1"], "Destination Port": ["20", "10"], "Protocol": ["6", "6"]})
        keys = canonical_group(frame, "2017-07-03")
        self.assertEqual(keys.iloc[0], keys.iloc[1])

    def test_clock_assumption_is_explicit_and_does_not_shift_pm_twice(self):
        parsed, repaired = parse_capture_time(pd.Series(["7/7/2017 3:56:00", "07/07/2017 3:56:00 PM"]), "2017-07-07")
        self.assertEqual(parsed.iloc[0], parsed.iloc[1])
        self.assertEqual(repaired, 1)

    def test_threshold_maximizes_feasible_recall(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        scores = np.array([0.8, 0.2, 0.9, 0.8, 0.1, 0.3])
        threshold = select_threshold(y, scores, 0.0)
        result = classification_metrics(y, scores, threshold)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["tp"], 1)
        self.assertIsNone(classification_metrics(np.array([]), np.array([]), 0.5)["ap"])

    def test_all_negative_operating_point_is_supported(self):
        y = np.array([0, 1])
        threshold = select_threshold(y, np.array([0.9, 0.1]), 0.0)
        result = classification_metrics(y, np.array([0.9, 0.1]), threshold)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["tp"], 0)
        self.assertIsNone(result["precision"])

    def test_float32_reject_all_threshold_stays_above_maximum(self):
        y = np.array([0, 1])
        scores = np.array([0.9, 0.1], dtype="float32")
        threshold = select_threshold(y, scores, 0.0)
        self.assertGreater(threshold, float(scores.max()))
        self.assertFalse(np.any(scores >= threshold))
        result = classification_metrics(y, scores, threshold)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["tp"], 0)

    def test_group_purging_and_chronology(self):
        starts = pd.date_range("2017-07-03 09:00", periods=1000, freq="30s")
        frame = pd.DataFrame({"_start": starts, "_end": starts + pd.Timedelta(seconds=1),
            "_group": [str(index) for index in range(1000)],
            "_record_hash": [str(index) for index in range(1000)], "_source": "capture.csv",
            "_row": np.arange(1000), "_label": np.where(np.arange(1000) % 2, "ATTACK", "BENIGN")})
        frame.loc[[200, 950], "_group"] = "long_connection"
        with tempfile.TemporaryDirectory() as directory:
            parts = split_flows(frame, Path(directory), settings())
            assigned = [set(part["_group"]) for part in parts.values()]
            self.assertFalse(assigned[0] & assigned[1])
            self.assertFalse(assigned[1] & assigned[2])
            self.assertFalse(any("long_connection" in keys for keys in assigned))

    def test_csv_audit_and_group_sample(self):
        frame = pd.DataFrame({"Flow ID": ["a", "a", "b"],
            "Source IP": ["1", "1", "2"], "Source Port": ["1", "1", "2"],
            "Destination IP": ["2", "2", "3"], "Destination Port": ["2", "2", "3"],
            "Protocol": ["6", "6", "17"], "Timestamp": ["3/7/2017 09:00:00"] * 3,
            "Flow Duration": ["100", "100", "200"], "Flow Packets/s": ["Inf", "Inf", "3"],
            "Label": ["BENIGN", "BENIGN", "Bot"]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            frame.to_csv(raw / "Monday-WorkingHours.csv", index=False)
            sample, audit = read_and_audit(raw, root, settings() | {"sample_fraction": 1.0})
            self.assertEqual(audit["raw_duplicate_records"], 1)
            self.assertEqual(len(sample), 2)
            self.assertEqual(audit["numeric_columns"]["Flow Packets/s"]["positive_inf"], 2)

    def test_scaler_uses_train_only(self):
        def flows(values):
            return pd.DataFrame({"value": values, "Flow Packets/s": values,
                "_protocol": 6, "_label": ["BENIGN", "ATTACK", "BENIGN", "ATTACK"]})
        parts = {"train": flows([0., 1., 2., 3.]), "validation": flows([100., 101., 102., 103.]),
                 "test": flows([1000., 1001., 1002., 1003.])}
        with tempfile.TemporaryDirectory() as directory:
            arrays = prepare_arrays(parts, {"raw_schema": ["value", "Flow Packets/s"]}, Path(directory), settings())
            # Prepared arrays are float32: summing standardized values can leave
            # a few ulps of rounding error even when the scaler is train-only.
            np.testing.assert_allclose(arrays["train"][0].mean(axis=0), 0.0, atol=1e-7, rtol=0)
            saved = joblib.load(Path(directory) / "preprocessor.joblib")
            np.testing.assert_array_equal(saved["pipeline"].named_steps["standardscaler"].mean_, [1.5, 1.5])
            self.assertGreater(float(arrays["test"][0].mean()), 100)

    def test_mlp_restores_saved_checkpoint(self):
        generator = np.random.default_rng(3)
        x = generator.normal(size=(64, 4)).astype("float32")
        y = (x[:, 0] > 0).astype("int64")
        config = settings() | {"mlp_max_epochs": 2, "mlp_patience": 1,
                               "mlp_width": 16, "mlp_batch_size": 16}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            model, details = mlp.train({"lr": 0.001, "weight_decay": 0.0001}, 42, config,
                                        (x, y), (x, y), output)
            checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(details["best_epoch"], checkpoint["epoch"])
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), checkpoint["state_dict"][key]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
