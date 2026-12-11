"""Tests for Streamlit app helpers, UI rendering, and clean-clone resilience."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

import src.app as app_module
from src.app import format_class_label, load_eval_metrics, plot_top_k_chart
from src.db.database import DatabaseManager, get_scan_history, save_feedback, save_scan
from src.ml.inference import (
    ABSTAIN_LABEL,
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    PlantDiseasePredictor,
    PredictionResult,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _MockPredictor:
    """Lightweight predictor stub used when model artifacts are absent on clean clones."""

    def __init__(self, confidence_threshold: float = 0.65, entropy_threshold: float | None = 0.85):
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.class_names = ["Potato___Early_blight", "Potato___Late_blight", "Tomato_healthy"]

    def predict(
        self,
        _source,
        confidence_threshold: float | None = None,
        entropy_threshold: float | None = None,
    ) -> PredictionResult:
        active_conf = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        if active_conf <= 0.0:
            return PredictionResult(
                status="ok",
                predicted_class="Potato___Early_blight",
                confidence=0.91,
                top_k={
                    "Potato___Early_blight": 0.91,
                    "Potato___Late_blight": 0.06,
                    "Tomato_healthy": 0.03,
                },
                latency_ms=12.4,
                gradcam_image=Image.new("RGB", (64, 64), color=(180, 90, 40)),
                retake_reason=None,
            )
        return PredictionResult(
            status="abstain",
            predicted_class=ABSTAIN_LABEL,
            confidence=0.38,
            top_k={"Tomato_healthy": 0.38, "Potato___Early_blight": 0.34},
            latency_ms=8.2,
            gradcam_image=None,
            retake_reason=None,
        )


def test_format_class_label_and_top_k_chart():
    assert format_class_label("Potato___Early_blight") == "Potato — Early blight"
    fig = plot_top_k_chart(
        {"Potato___Early_blight": 0.7, "Potato___Late_blight": 0.2, "Tomato_healthy": 0.1},
        top_n=3,
    )
    assert len(fig.data) == 1
    assert len(fig.data[0].x) == 3


def test_load_eval_metrics_reads_real_artifact():
    metrics = load_eval_metrics()
    if metrics is not None:
        assert "overall_accuracy" in metrics
        assert "macro_f1" in metrics


def test_app_renders_real_or_mocked_flows_cleanly(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "ui_test.db"
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")

    db = DatabaseManager(
        database_url=f"sqlite:///{db_file.as_posix()}",
        uploads_dir=uploads_dir,
    )

    artifacts_present = DEFAULT_MODEL_PATH.is_file() and DEFAULT_CLASS_NAMES_PATH.is_file()
    guest_id = "test-guest-session"

    leaf_img = Image.new("RGB", (128, 128), color=(40, 140, 40))
    if artifacts_present:
        real_img_path = PROJECT_ROOT / "test img" / "Potato___Early_blight.JPG"
        if not real_img_path.is_file():
            real_img_path = next((PROJECT_ROOT / "PlantVillage").glob("*_*/*.JPG"), leaf_img)
        predictor_ok = PlantDiseasePredictor(
            confidence_threshold=0.0,
            entropy_threshold=None,
            device="cpu",
        )
        res_ok = predictor_ok.predict(real_img_path)
        img_source = real_img_path
        predictor_gated = PlantDiseasePredictor(
            confidence_threshold=0.65,
            entropy_threshold=0.85,
            device="cpu",
        )
    else:
        predictor_ok = _MockPredictor(confidence_threshold=0.0, entropy_threshold=None)
        res_ok = predictor_ok.predict(leaf_img)
        img_source = leaf_img
        predictor_gated = _MockPredictor(confidence_threshold=0.65, entropy_threshold=0.85)

    assert res_ok.status == "ok"
    assert res_ok.gradcam_image is not None

    scan_ok = save_scan(
        image=img_source,
        gradcam_image=res_ok.gradcam_image,
        status=res_ok.status,
        session_id=guest_id,
        predicted_class=res_ok.predicted_class,
        confidence=res_ok.confidence,
        top_k=res_ok.top_k,
        latency_ms=res_ok.latency_ms,
        db=db,
    )
    save_feedback(
        scan_id=scan_ok["id"],
        is_helpful=True,
        corrected_class=None,
        notes="Clear Grad-CAM focus",
        db=db,
    )

    rng = np.random.default_rng(7)
    noise_img = Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8))
    res_noise = predictor_gated.predict(noise_img)
    assert res_noise.status in {"abstain", "retake"}
    if res_noise.status == "abstain":
        assert res_noise.predicted_class == ABSTAIN_LABEL

    save_scan(
        image=noise_img,
        gradcam_image=res_noise.gradcam_image,
        status=res_noise.status,
        session_id=guest_id,
        predicted_class=res_noise.predicted_class,
        confidence=res_noise.confidence,
        top_k=res_noise.top_k,
        latency_ms=res_noise.latency_ms,
        db=db,
    )

    history = get_scan_history(guest_session_id=guest_id, db=db)
    assert len(history) == 2
    assert any(item["feedback"] is not None and item["feedback"]["is_helpful"] for item in history)
    db.dispose()

    if artifacts_present:
        at = AppTest.from_file("app.py", default_timeout=30)
        at.run()
    else:
        with patch.object(app_module, "get_predictor", return_value=_MockPredictor()):
            at = AppTest.from_file("app.py", default_timeout=30)
            at.run()

    assert not at.exception
    assert len(at.title) >= 1
    assert "Plant Disease Identification" in at.title[0].value


def test_app_renders_on_clean_clone_without_artifacts(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'clean_clone.db').as_posix()}")
    app_module.get_predictor.clear()
    try:
        with patch.object(
            app_module,
            "get_predictor",
            side_effect=FileNotFoundError("Model checkpoint not found"),
        ):
            at = AppTest.from_file("app.py", default_timeout=30)
            at.run()
            assert not at.exception
            assert any("Model artifacts could not be loaded" in err.value for err in at.error)
    finally:
        app_module.get_predictor.clear()
