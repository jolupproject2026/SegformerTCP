import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.prepare_tcp_data import audit_route, build_route_index, route_splits, sha256
from src.tcp_integration.training import tcp_loss
from src.tcp_integration.training_data import TCPTrainingDataset, RouteBatchSampler, local_points, training_rgb


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_route(self, root, name="route", frames=28):
        route = root / name
        for folder in ("anno", "expert_assessment", "camera/rgb_front", "camera/rgb_front_left", "camera/rgb_front_right"):
            (route / folder).mkdir(parents=True)
        for i in range(frames):
            anno = dict(x=float(i), y=2., theta=np.pi/2, speed=-.001, x_target=50., y_target=3., next_command=4, only_ap_brake=False)
            with gzip.open(route / "anno" / f"{i:05}.json.gz", "wt") as f:
                json.dump(anno, f)
            # Real Bench2Drive expert layout: -0001 .. N-2.
            expert = np.zeros(1538, np.float32)
            expert[-2:] = [i * .1, 5]
            np.savez(route / "expert_assessment" / f"{i-1:05}.npz", expert)
            for c, value in (("rgb_front", 100), ("rgb_front_left", 50), ("rgb_front_right", 150)):
                Image.new("RGB", (1600, 900), (value, value, value)).save(route / "camera" / c / f"{i:05}.jpg")
        return route

    def test_audit_and_public_index_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            route = self.make_route(Path(tmp))
            result = audit_route(str(route))
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["training_samples"], 2)
            data = build_route_index(route)
            self.assertEqual(len(data["front_img"]), 2)
            self.assertEqual(data["future_x"][1], [6., 11., 16., 21.])
            self.assertEqual(data["future_action_index"][0], [5] * 4)
            self.assertEqual(data["feature"][0].shape, (1536,))
            # Equal counts alone cannot detect a missing interior expert file.
            source = route / "expert_assessment/00007.npz"
            source.rename(route / "expert_assessment/99999.npz")
            result = audit_route(str(route))
            self.assertFalse(result["ok"])

    def test_corruption_and_nonfinite_label_are_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            route = self.make_route(Path(tmp))
            (route / "camera/rgb_front/00000.jpg").write_bytes(b"broken JPEG")
            path = route / "anno/00002.json.gz"
            with gzip.open(path, "rt") as f:
                anno = json.load(f)
            anno["theta"] = float("nan")
            with gzip.open(path, "wt") as f:
                json.dump(anno, f)
            result = audit_route(str(route))
            self.assertFalse(result["ok"])
            self.assertTrue(any("theta" in e for e in result["errors"]))
            self.assertTrue(any("rgb_front/00000" in e for e in result["errors"]))

    def test_existing_splits_preserved_and_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                (root / (split + ".jsonl")).write_text(json.dumps({"clip": split, "split": split}) + "\n")
            first, _ = route_splits(root, ["train", "val", "test", "unseen"])
            second, _ = route_splits(root, ["unseen", "test", "val", "train"])
            self.assertEqual(first, second)
            self.assertEqual(first["test"], "test")
            with (root / "val.jsonl").open("a") as f:
                f.write(json.dumps({"clip": "train"}) + "\n")
            with self.assertRaisesRegex(ValueError, "leakage"):
                route_splits(root, list(first))

    def test_loader_matches_geometry_and_checks_mask_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route = self.make_route(root / "clips")
            data = build_route_index(route)
            shard = root / "route.npy"
            np.save(shard, data)
            index = root / "index.json"
            index.write_text(json.dumps({"clips_root": str(root / "clips"), "shards": [
                {"route": "route", "split": "train", "samples": 2, "path": shard.name, "sha256": sha256(shard)}]}))
            masks = root / "masks"
            (masks / "route").mkdir(parents=True)
            meta = masks / "metadata.json"
            meta.write_text(json.dumps({"index_sha256": sha256(index)}))
            (masks / "complete.json").write_text(json.dumps({"metadata_sha256": sha256(meta)}))
            source = route / "camera/rgb_front/00000.jpg"
            np.savez(masks / "route/00000.npz", mask=np.full((256, 900), .25, np.float16), source_sha256=np.array(sha256(source)))
            ds = TCPTrainingDataset(index, "train", masks_root=masks)
            item = ds[0]
            self.assertEqual(item["front_img"].shape, (4, 256, 900))
            self.assertTrue(torch.all(item["front_img"][3] == .25))
            np.testing.assert_allclose(item["waypoints"], [[5,0],[10,0],[15,0],[20,0]], atol=1e-5)
            np.testing.assert_allclose(item["target_point"], [50,1], atol=1e-5)
            self.assertEqual(item["target_command"].tolist(), [0,0,0,1,0,0])
            self.assertEqual(item["future_feature"].shape, (4, 1536))
            self.assertEqual(sorted(i for b in RouteBatchSampler(ds, 1) for i in b), [0,1])
            source.write_bytes(b"changed")
            # Rebuild JPEG to keep decoder valid but change source identity.
            Image.new("RGB", (1600,900)).save(source)
            with self.assertRaisesRegex(ValueError, "different image"):
                ds[0]

    def test_current_and_every_future_action_receive_gradients(self):
        pred = {"action_index": torch.zeros(2,39,requires_grad=True),
                "future_action_index": [torch.zeros(2,39,requires_grad=True) for _ in range(4)],
                "pred_speed": torch.zeros(2,1), "pred_wp": torch.zeros(2,4,2),
                "pred_value_traj": torch.zeros(2,1), "pred_value_ctrl": torch.zeros(2,1),
                "pred_features_traj": torch.zeros(2,1536), "pred_features_ctrl": torch.zeros(2,1536),
                "future_feature": [torch.zeros(2,1536) for _ in range(4)]}
        batch = {"action_index": torch.ones(2,dtype=torch.long),
                 "future_action_index": torch.ones(2,4,dtype=torch.long),
                 "speed": torch.zeros(2), "value": torch.zeros(2), "waypoints": torch.zeros(2,4,2),
                 "feature": torch.zeros(2,1536), "future_feature": torch.zeros(2,4,1536)}
        loss, _ = tcp_loss(pred, batch)
        loss.backward()
        for value in [pred["action_index"], *pred["future_action_index"]]:
            self.assertGreater(value.grad.abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
