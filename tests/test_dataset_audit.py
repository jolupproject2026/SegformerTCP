import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.audit_segformer_dataset import inspect, main


class AuditTests(unittest.TestCase):
    def test_reports_bad_values_and_manifest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            np.savez(path, rgb=np.zeros((4, 8, 3), np.uint8), gt_mask=np.full((4, 8), 2.0),
                     frame_id="clip/1", scenario_id="clip")
            row = inspect((path, "train", {"frame_id": "clip/1", "clip": "clip", "empty": True, "mask_max": 0}))
            self.assertIn("Invalid mask", row["error"])
            self.assertIn("empty flag mismatch", row["error"])

    def test_reports_corrupt_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.npz"
            path.write_bytes(b"not a zip archive")
            self.assertTrue(inspect((path, "train", None))["error"])

    def test_full_audit_detects_cross_split_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifests").mkdir()
            for split in ("train", "val", "test"):
                (root / split).mkdir()
                np.savez(root / split / "1.npz", rgb=np.zeros((4, 8, 3), np.uint8),
                         gt_mask=np.zeros((4, 8), np.float32), frame_id="clip/1", scenario_id="clip")
                row = {"file": f"{split}/1.npz", "frame_id": "clip/1", "clip": "clip", "empty": True, "mask_max": 0}
                (root / "manifests" / f"{split}.jsonl").write_text(json.dumps(row), encoding="utf-8")
            output = root / "audit"
            with patch("sys.argv", ["audit", "--data-root", str(root), "--out-dir", str(output)]):
                self.assertEqual(main(), 1)
            report = json.loads((output / "summary.json").read_text())
            self.assertFalse(report["integrity_ok"])
            self.assertEqual(report["overlap"]["train/val"]["frame_id"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
