"""Smoke tests for repository structure and module imports."""

from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProjectLayoutTests(unittest.TestCase):
    def test_expected_directories_exist(self):
        for rel in ("src", "src/ml", "src/db", "artifacts", "tests"):
            self.assertTrue((PROJECT_ROOT / rel).is_dir(), f"Missing directory: {rel}")

    def test_ml_module_imports(self):
        from src.ml import PlantDiseasePredictor, PredictionResult
        from src.ml.inference import (
            PlantDiseasePredictor as DirectPredictor,
            PredictionResult as DirectResult,
        )

        self.assertIs(PlantDiseasePredictor, DirectPredictor)
        self.assertIs(PredictionResult, DirectResult)

    def test_models_dataclass_imports(self):
        from src.models import Alert, Dashboard, DataSource, User, Visualization

        self.assertEqual(
            [User.__name__, DataSource.__name__, Dashboard.__name__, Visualization.__name__, Alert.__name__],
            ["User", "DataSource", "Dashboard", "Visualization", "Alert"],
        )


if __name__ == "__main__":
    unittest.main()
