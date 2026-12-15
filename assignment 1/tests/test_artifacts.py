"""Submission integrity checks use disposable files, never the real checkpoints."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from dlc.artifacts import inspect_run, required_files, write_manifest


class ArtifactIntegrityChecks(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.run = Path(self.workspace.name) / "test_run"
        self.run.mkdir()
        records = {
            "config.json": {"seeds": [42, 1024, 2026]},
            "prepared.json": {"code_sha256": {"run.py": hashlib.sha256(b"pass\n").hexdigest()}},
            "evaluation_complete.json": {"meets_three_error_case_requirement": True},
        }
        for name, value in records.items():
            (self.run / name).write_text(json.dumps(value), encoding="utf-8")
        for name in required_files(self.run):
            path = self.run / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(b"pass\n" if name == "source/run.py" else b"fixture")
        write_manifest(self.run)

    def test_complete_fixture_passes(self):
        self.assertTrue(inspect_run(self.run)["ready"])

    def test_missing_checkpoint_is_detected(self):
        (self.run / "mlp/seed_42/best.pt").unlink()
        result = inspect_run(self.run)
        self.assertFalse(result["ready"])
        self.assertIn("Missing mlp/seed_42/best.pt", result["problems"])

    def test_changed_checkpoint_is_detected(self):
        (self.run / "tree/seed_42/model.joblib").write_bytes(b"changed")
        self.assertFalse(inspect_run(self.run)["ready"])

    def test_resealed_changed_historical_source_still_fails(self):
        (self.run / "source/run.py").write_bytes(b"print('different')\n")
        write_manifest(self.run)
        self.assertIn("Recorded source hash differs: run.py", inspect_run(self.run)["problems"])

    def test_unlisted_file_is_detected(self):
        (self.run / "unlisted.txt").write_text("extra", encoding="utf-8")
        self.assertFalse(inspect_run(self.run)["ready"])

    def test_manifest_cannot_reference_parent_files(self):
        path = self.run / "artifact_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["files"]["../outside"] = {"bytes": 0, "sha256": "invalid"}
        path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertIn("Invalid artifact path: ../outside", inspect_run(self.run)["problems"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
