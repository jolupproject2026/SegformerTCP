"""CPU integration tests with a real, small SegFormer; no Hub access needed."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

from scripts import infer_occlusion_masks as inference
from scripts import train_segformer_occlusion as training
from src.blindspot.segformer_risk import (
    DummyOcclusionCNN, SegformerRiskModel, load_checkpoint, model_from_checkpoint,
)
from src.datasets.occlusion_dataset import OcclusionDataset


def tiny_network(num_labels=1):
    return SegformerForSemanticSegmentation(SegformerConfig(
        num_labels=num_labels, hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1],
        num_attention_heads=[1, 2, 4, 8], decoder_hidden_size=16,
    ))


class SegformerRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "manifests").mkdir()
        rng = np.random.default_rng(42)
        for split, count in [("train", 4), ("val", 2), ("test", 1)]:
            (self.root / split).mkdir()
            rows = []
            for index in range(count):
                mask = np.zeros((64, 96), np.float32)
                if index == 0:
                    mask[16:48, 24:72] = 0.2
                filename = f"{split}/{index}.npz"
                np.savez(self.root / filename, rgb=rng.integers(0, 256, (64, 96, 3), dtype=np.uint8),
                         gt_mask=mask, frame_id=f"{split}/{index}")
                rows.append({"file": filename, "empty": index != 0})
            (self.root / "manifests" / f"{split}.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    def test_dataset_preserves_soft_targets_and_rejects_bad_ranges(self):
        sample = OcclusionDataset(self.root, image_size=(32, 48))[0]
        self.assertEqual(tuple(sample["labels"].shape), (1, 32, 48))
        self.assertAlmostEqual(sample["labels"].max().item(), 0.2, places=6)
        self.assertTrue(((sample["labels"] > 0) & (sample["labels"] < 1)).any())
        with self.assertRaisesRegex(ValueError, "Floating RGB"):
            OcclusionDataset._prepare_rgb(np.full((4, 4, 3), 128, np.float32), Path("bad.npz"))
        with self.assertRaisesRegex(ValueError, "gt_mask"):
            OcclusionDataset._prepare_mask(np.full((4, 4), 255, np.uint8), Path("bad.npz"))

    def test_shared_resize_keeps_rgb_and_soft_mask_aligned(self):
        mask = np.zeros((64, 96), np.float32)
        mask[15:41, 21:61] = 0.3
        np.savez(self.root / "train/0.npz", rgb=np.repeat(mask[..., None], 3, axis=2), gt_mask=mask)
        sample = OcclusionDataset(self.root, image_size=(32, 48))[0]
        torch.testing.assert_close(sample["pixel_values"][0], sample["labels"][0])

    def test_resize_keeps_unit_targets_in_valid_range(self):
        np.savez(self.root / "train/0.npz", rgb=np.full((900, 1600, 3), 255, np.uint8),
                 gt_mask=np.ones((900, 1600), np.float32))
        sample = OcclusionDataset(self.root, image_size=(288, 512))[0]
        for key in ("pixel_values", "labels"):
            self.assertLessEqual(sample[key].max().item(), 1.0)
            self.assertGreaterEqual(sample[key].min().item(), 0.0)

    def test_balanced_sampling_allocates_half_probability_to_each_group(self):
        weights = training.balanced_weights(OcclusionDataset(self.root))
        self.assertAlmostEqual(weights[0].item(), 0.5)
        self.assertAlmostEqual(weights[1:].sum().item(), 0.5)

    def test_segformer_backward_and_offline_checkpoint_roundtrip(self):
        model = SegformerRiskModel(tiny_network(), image_size=(64, 96))
        rgb = torch.rand(2, 3, 71, 103)
        logits = model(rgb)
        self.assertEqual(tuple(logits.shape), (2, 1, 71, 103))
        nn.functional.binary_cross_entropy_with_logits(logits, torch.full_like(logits, 0.2)).backward()
        self.assertIsNotNone(model.network.segformer.encoder.patch_embeddings[0].proj.weight.grad)
        model.eval()
        checkpoint = {"model": "segformer", "model_state_dict": model.state_dict(), **model.checkpoint_metadata()}
        path = self.root / "checkpoint.pt"
        torch.save(checkpoint, path)
        with patch.object(SegformerForSemanticSegmentation, "from_pretrained", side_effect=AssertionError("network forbidden")):
            restored, name = model_from_checkpoint(load_checkpoint(path))
        self.assertEqual(name, "segformer")
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(rgb), model(rgb), rtol=0, atol=0)

    def test_legacy_dummy_checkpoint_still_loads(self):
        dummy = DummyOcclusionCNN().eval()
        restored, name = model_from_checkpoint({"model": "dummy", "model_state_dict": dummy.state_dict()})
        restored.eval()
        rgb = torch.rand(1, 3, 32, 32)
        self.assertEqual(name, "dummy")
        torch.testing.assert_close(dummy(rgb), restored(rgb))

    def test_zero_predictions_are_penalized_for_soft_risk(self):
        class ZeroRisk(nn.Module):
            def forward(self, rgb):
                return torch.full_like(rgb[:, :1], -40)
        loader = torch.utils.data.DataLoader(OcclusionDataset(self.root, "val"), batch_size=2)
        result = training.validate(ZeroRisk(), loader, torch.device("cpu"))
        self.assertAlmostEqual(result["val_risk_mae"], 0.2, places=5)
        self.assertAlmostEqual(result["val_balanced_mae"], 0.1, places=5)
        self.assertEqual(result["val_recall"], 0)
        self.assertGreater(result["val_risk_pixels"], 0)

    def test_train_resume_and_rgb_only_inference(self):
        pretrained = self.root / "pretrained"
        tiny_network(num_labels=3).save_pretrained(pretrained)
        SegformerImageProcessor().save_pretrained(pretrained)
        common = ["train", "--data-root", str(self.root), "--pretrained", str(pretrained),
                  "--image-size", "64", "96", "--batch-size", "2", "--device", "cpu"]
        run1, run2, uninterrupted = [self.root / name for name in ("run1", "run2", "uninterrupted")]
        with patch("sys.argv", common + ["--epochs", "1", "--out-dir", str(run1)]):
            self.assertEqual(training.main(), 0)
        with patch("sys.argv", common + ["--epochs", "2", "--resume", str(run1 / "last_model.pt"), "--out-dir", str(run2)]):
            self.assertEqual(training.main(), 0)
        with patch("sys.argv", common + ["--epochs", "2", "--out-dir", str(uninterrupted)]):
            self.assertEqual(training.main(), 0)
        resumed = load_checkpoint(run2 / "last_model.pt")
        continuous = load_checkpoint(uninterrupted / "last_model.pt")
        self.assertEqual(resumed["epoch"], 2)
        for name, weight in resumed["model_state_dict"].items():
            torch.testing.assert_close(weight, continuous["model_state_dict"][name], rtol=0, atol=0)
        with (run2 / "train_log.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 1)
        np.savez(self.root / "test/0.npz", rgb=np.full((71, 103, 3), 128, np.uint8), frame_id="rgb_only")
        output = self.root / "predictions"
        with patch("sys.argv", ["infer", "--data-root", str(self.root), "--split", "test",
                                "--checkpoint", str(run2 / "best_model.pt"), "--out-dir", str(output),
                                "--device", "cpu", "--save-overlay"]):
            self.assertEqual(inference.main(), 0)
        pred = np.load(output / "rgb_only.npy")
        self.assertEqual(pred.shape, (71, 103))
        self.assertEqual(pred.dtype, np.float32)
        self.assertTrue(np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1)
        self.assertTrue((output / "overlays/rgb_only.png").exists())
        with patch("sys.argv", common + ["--epochs", "1", "--out-dir", str(run1)]):
            with self.assertRaises(FileExistsError):
                training.main()


if __name__ == "__main__":
    unittest.main()
