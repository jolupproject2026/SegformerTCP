import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.run_tcp_closed_loop_eval import checkpoint_details, summarize_checkpoint


class ClosedLoopRecordTests(unittest.TestCase):
    def test_checkpoint_epoch_and_channel_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save({"format": "tcp_finetune_v1", "epoch": 1,
                        "config": {"channels": 3,
                                   "public_tcp_sha256": "e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe",
                                   "index_sha256": "same-index"}}, path)
            self.assertEqual(checkpoint_details(path, 3)["epoch_one_based"], 2)
            with self.assertRaises(ValueError):
                checkpoint_details(path, 4)

    def test_route_results_remain_visible_when_run_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            path.write_text(json.dumps({
                "entry_status": "Crashed",
                "_checkpoint": {
                    "records": [{"route_id": "RouteScenario_0_rep0", "status": "Failed",
                                 "scores": {"score_route": 40, "score_composed": 20},
                                 "infractions": {"collisions_vehicle": ["collision"]}}],
                    "global_record": {"status": "Failed",
                                      "scores_mean": {"score_composed": 20}},
                },
            }), encoding="utf-8")
            result = summarize_checkpoint(path, expected_routes=10)
            self.assertEqual(result["recorded_routes"], 1)
            self.assertEqual(result["routes"][0]["infractions"]["collisions_vehicle"], 1)
            self.assertEqual(result["global_scores_mean"]["score_composed"], 20)


if __name__ == "__main__":
    unittest.main()
