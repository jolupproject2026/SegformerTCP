import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.prepare_tcp_data import select_audited_routes, sha256
from scripts.create_tcp_smoke_index import create_smoke_index
from scripts.runpod_tcp import build_commands


class HandoffTests(unittest.TestCase):
    def test_failed_routes_require_explicit_exclusion_and_complete_audit(self):
        rows = [{"route": "good", "ok": True}, {"route": "bad", "ok": False}]
        summary = dict(checked=2, total=2, invalid=1, integrity_ok=False)
        with self.assertRaisesRegex(ValueError, "explicitly"):
            select_audited_routes(summary, rows, ["good", "bad"])
        included, excluded = select_audited_routes(summary, rows, ["good", "bad"], True)
        self.assertEqual(included, ["good"])
        self.assertEqual(excluded, [rows[1]])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            select_audited_routes({**summary, "checked": 1}, rows, ["good", "bad"], True)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            select_audited_routes(summary, [rows[0], rows[0]], ["good", "bad"], True)

    def test_smoke_excludes_test_and_separates_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = []
            for split in ("train", "val", "test"):
                path = root / (split + ".npy")
                np.save(path, {"front_img": [[f"/old/{i:05}.jpg"] for i in range(8)], "speed": list(range(8))})
                shards.append(dict(route=split, split=split, samples=8, frames=34, path=path.name, sha256=sha256(path)))
            index = root / "index.json"
            index.write_text(json.dumps({"shards": shards, "clips_root": "/old"}))
            smoke = create_smoke_index(index, root / "smoke", 4, 2)
            data = json.loads(smoke.read_text())
            self.assertEqual([r["split"] for r in data["shards"]], ["train", "val"])
            self.assertEqual(data["shards"][0]["frame_ids"], ["00000", "00001", "00002", "00003"])
            self.assertNotEqual(sha256(index), sha256(smoke))
            self.assertEqual(create_smoke_index(index, root / "smoke", 4, 2), smoke)
            with self.assertRaisesRegex(ValueError, "Different"):
                create_smoke_index(index, root / "smoke", 5, 2)

    def test_runner_separates_smoke_full_resume_and_rgb_baseline(self):
        config = dict(epochs=3, batch_size=4, workers=4, lr=1e-5, seed=42, amp=False,
                      smoke_train_samples=64, smoke_val_samples=16, smoke_train_batches=8, smoke_val_batches=4)
        root = Path("/workspace/tcp_run")
        smoke = build_commands("smoke", root, config)
        self.assertEqual(len(smoke), 3)
        self.assertIn("--max-train-batches", smoke[-1])
        self.assertTrue(any("smoke_masks" in x for x in smoke[-1]))
        full = build_commands("train", root, config)[0]
        self.assertNotIn("--max-train-batches", full)
        self.assertNotIn("--resume", full)
        self.assertFalse(any("smoke_" in x for x in full))
        resume = build_commands("resume", root, config)[0]
        self.assertIn("--resume", resume)
        rgb = build_commands("train", root, config, channels=3)[0]
        self.assertNotIn("--masks-root", rgb)
        self.assertEqual(rgb[rgb.index("--channels")+1], "3")


if __name__ == "__main__":
    unittest.main()
