"""Unit tests for shared preprocessing and PyTorch training pipeline."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ml.preprocessing import (
    IMAGE_SIZE,
    get_eval_transform,
    get_train_transform,
    load_image_rgb,
    preprocess_image,
)
from src.ml.train import (
    _run_epoch,
    build_model,
    compute_test_metrics,
    create_stratified_splits,
    discover_dataset,
    train_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class PreprocessingTests(unittest.TestCase):
    def test_load_image_rgb_converts_grayscale_and_rgba(self):
        gray = Image.new("L", (40, 30), color=128)
        rgba = Image.new("RGBA", (40, 30), color=(10, 20, 30, 255))

        self.assertEqual(load_image_rgb(gray).mode, "RGB")
        self.assertEqual(load_image_rgb(rgba).mode, "RGB")

    def test_load_image_rgb_applies_exif_orientation(self):
        img = Image.new("RGB", (60, 30), color=(255, 0, 0))
        exif = img.getexif()
        exif[274] = 6  # Rotate 270 CW / 90 CW display -> swaps 60x30 to 30x60
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rotated.jpg"
            img.save(path, exif=exif)
            loaded = load_image_rgb(path)
            self.assertEqual(loaded.size, (30, 60))
            self.assertEqual(loaded.mode, "RGB")

    def test_eval_and_train_transforms_output_shape(self):
        img = Image.new("RGB", (100, 80), color=(50, 100, 150))
        eval_tensor = preprocess_image(img, transform=get_eval_transform(), add_batch_dim=True)
        train_tensor = preprocess_image(img, transform=get_train_transform(), add_batch_dim=False)

        self.assertEqual(tuple(eval_tensor.shape), (1, 3, *IMAGE_SIZE))
        self.assertEqual(tuple(train_tensor.shape), (3, *IMAGE_SIZE))
        self.assertEqual(eval_tensor.dtype, torch.float32)


class TrainingPipelineTests(unittest.TestCase):
    def test_discover_plantvillage_skips_nested_duplicate(self):
        pv_dir = PROJECT_ROOT / "PlantVillage"
        if not pv_dir.is_dir():
            self.skipTest("PlantVillage dataset not present")
        paths, labels, class_names, class_counts = discover_dataset(pv_dir)
        self.assertEqual(len(class_names), 15)
        self.assertNotIn("PlantVillage", class_names)
        self.assertEqual(len(paths), 20638)
        self.assertEqual(len(labels), 20638)
        self.assertEqual(sum(class_counts.values()), 20638)

    def test_stratified_splits_and_metrics(self):
        paths = [Path(f"img_{i}.jpg") for i in range(40)]
        labels = [0] * 20 + [1] * 20
        (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = create_stratified_splits(
            paths, labels, seed=42
        )
        self.assertEqual((len(x_tr), len(x_val), len(x_te)), (28, 6, 6))
        self.assertEqual(y_tr.count(0), 14)
        self.assertEqual(y_val.count(0), 3)
        self.assertEqual(y_te.count(0), 3)

        metrics = compute_test_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["c0", "c1"])
        self.assertAlmostEqual(metrics["overall_accuracy"], 0.75)
        self.assertEqual(metrics["per_class_recall"]["c0"], 0.5)
        self.assertEqual(metrics["per_class_recall"]["c1"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])

    def test_synthetic_end_to_end_pipeline_no_pretrained(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            artifacts_dir = tmp_path / "artifacts"
            for cls_name, color in [("Healthy", (0, 180, 0)), ("Diseased", (160, 80, 20))]:
                cls_dir = data_dir / cls_name
                cls_dir.mkdir(parents=True)
                for i in range(10):
                    Image.new("RGB", (64, 64), color=color).save(cls_dir / f"img_{i}.jpg")

            metrics = train_pipeline(
                data_dir=data_dir,
                artifacts_dir=artifacts_dir,
                epochs=1,
                batch_size=4,
                pretrained=False,
            )
            self.assertTrue((artifacts_dir / "plant_disease_model.pth").is_file())
            self.assertTrue((artifacts_dir / "class_names.json").is_file())
            self.assertTrue((artifacts_dir / "eval_metrics.json").is_file())
            self.assertEqual(metrics["splits"], {"train": 14, "val": 3, "test": 3, "total": 20})

    def test_frozen_backbone_preserves_batchnorm_running_stats(self):
        model = build_model(num_classes=3, pretrained=False, freeze_backbone=True)
        bn_layers = [m for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)]
        self.assertGreater(len(bn_layers), 0)

        before_means = [bn.running_mean.clone() for bn in bn_layers]
        before_vars = [bn.running_var.clone() for bn in bn_layers]

        x = torch.randn(4, 3, 224, 224) * 5.0 + 3.0
        y = torch.tensor([0, 1, 2, 0])
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
        _run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"), optimizer=optimizer)

        for bn, mean_before, var_before in zip(bn_layers, before_means, before_vars):
            self.assertFalse(bn.training)
            self.assertTrue(torch.equal(bn.running_mean, mean_before))
            self.assertTrue(torch.equal(bn.running_var, var_before))


if __name__ == "__main__":
    unittest.main()
