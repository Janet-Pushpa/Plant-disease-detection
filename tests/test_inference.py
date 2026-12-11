"""Pytest suite for inference, quality gating, abstention, and Grad-CAM."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import pytest

from src.ml.inference import (
    ABSTAIN_LABEL,
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    PlantDiseasePredictor,
    PredictionResult,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANTVILLAGE_DIR = PROJECT_ROOT / "PlantVillage"


def _find_real_plantvillage_image() -> Path:
    for ext in ("*.JPG", "*.jpg", "*.jpeg", "*.png"):
        matches = sorted(PLANTVILLAGE_DIR.glob(f"*_*/{ext}"))
        if matches:
            return matches[0]
    pytest.skip("No real PlantVillage dataset image found.")


@pytest.fixture(scope="module")
def predictor_artifacts_available():
    if not DEFAULT_MODEL_PATH.is_file() or not DEFAULT_CLASS_NAMES_PATH.is_file():
        pytest.skip("Trained model artifacts are not present in artifacts/.")


def test_real_image_returns_valid_class_and_gradcam(predictor_artifacts_available):
    image_path = _find_real_plantvillage_image()
    predictor = PlantDiseasePredictor(
        confidence_threshold=0.0,
        entropy_threshold=None,
        device="cpu",
    )

    result = predictor.predict(image_path)

    assert isinstance(result, PredictionResult)
    assert result.status == "ok"
    assert result.predicted_class in predictor.class_names
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.top_k) == min(5, len(predictor.class_names))
    probs = list(result.top_k.values())
    assert probs == sorted(probs, reverse=True)
    assert result.latency_ms > 0.0
    assert result.retake_reason is None
    assert isinstance(result.gradcam_image, Image.Image)
    assert result.gradcam_image.mode == "RGB"
    with Image.open(image_path) as orig:
        assert result.gradcam_image.size == orig.size


def test_blank_image_triggers_retake_gate(predictor_artifacts_available):
    predictor = PlantDiseasePredictor(device="cpu")
    blank = Image.new("RGB", (256, 256), color=(128, 128, 128))

    result = predictor.predict(blank)

    assert result.status == "retake"
    assert result.predicted_class is None
    assert result.confidence == 0.0
    assert result.gradcam_image is None
    assert result.retake_reason is not None and len(result.retake_reason) > 0


def test_blurry_and_extreme_exposure_images_trigger_retake(predictor_artifacts_available):
    predictor = PlantDiseasePredictor(device="cpu")

    # Underexposed (near black)
    dark = Image.new("RGB", (256, 256), color=(5, 5, 5))
    dark_arr = np.array(dark)
    dark_arr[::16, ::16] = (40, 40, 40)  # add slight variance so brightness check triggers
    dark_res = predictor.predict(Image.fromarray(dark_arr))
    assert dark_res.status == "retake"
    assert "dark" in (dark_res.retake_reason or "").lower()

    # Overexposed (near white)
    bright_arr = np.full((256, 256, 3), 250, dtype=np.uint8)
    bright_arr[::16, ::16] = (200, 200, 200)
    bright_res = predictor.predict(Image.fromarray(bright_arr))
    assert bright_res.status == "retake"
    assert "overexposed" in (bright_res.retake_reason or "").lower()

    # Severely blurred high-contrast image (preserves global std while destroying sharp edges)
    split_arr = np.zeros((256, 256, 3), dtype=np.uint8)
    split_arr[:, :128] = (30, 110, 30)
    split_arr[:, 128:] = (170, 210, 170)
    blurry = Image.fromarray(split_arr).filter(ImageFilter.GaussianBlur(radius=12))
    blur_res = predictor.predict(blurry)
    assert blur_res.status == "retake"
    assert "blurry" in (blur_res.retake_reason or "").lower()


def test_corrupted_file_triggers_retake(predictor_artifacts_available, tmp_path):
    predictor = PlantDiseasePredictor(device="cpu")
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not-a-valid-jpeg-stream")

    result = predictor.predict(bad_file)

    assert result.status == "retake"
    assert result.retake_reason is not None
    assert result.gradcam_image is None


def test_noisy_image_triggers_abstain_gate(predictor_artifacts_available):
    predictor = PlantDiseasePredictor(device="cpu")
    assert predictor.confidence_threshold == 0.65
    assert predictor.entropy_threshold == 0.85

    rng = np.random.default_rng(123)
    noise_arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    noise_img = Image.fromarray(noise_arr)

    result = predictor.predict(noise_img)

    assert result.status in {"abstain", "retake"}
    if result.status == "abstain":
        assert result.predicted_class == ABSTAIN_LABEL
        assert result.gradcam_image is None
        assert len(result.top_k) > 0


def test_entropy_gate_abstains_even_with_zero_confidence_threshold(predictor_artifacts_available, monkeypatch):
    import torch

    image_path = _find_real_plantvillage_image()
    predictor = PlantDiseasePredictor(
        confidence_threshold=0.0,
        entropy_threshold=0.85,
        device="cpu",
    )

    num_classes = len(predictor.class_names)
    # Construct near-uniform logits (high normalized entropy ~ 1.0) while confidence_threshold=0.0
    uniform_logits = torch.zeros((1, num_classes), dtype=torch.float32)
    uniform_logits[0, 0] = 0.2
    monkeypatch.setattr(predictor.model, "forward", lambda _x: uniform_logits)

    result = predictor.predict(image_path)

    assert result.status == "abstain"
    assert result.predicted_class == ABSTAIN_LABEL
    assert result.gradcam_image is None


def test_predict_threshold_overrides_do_not_mutate_predictor(predictor_artifacts_available):
    image_path = _find_real_plantvillage_image()
    predictor = PlantDiseasePredictor(device="cpu")

    predictor.predict(image_path, confidence_threshold=0.0, entropy_threshold=None)

    assert predictor.confidence_threshold == 0.65
    assert predictor.entropy_threshold == 0.85


def test_upload_content_size_and_format_validation(predictor_artifacts_available, tmp_path):
    predictor = PlantDiseasePredictor(max_file_bytes=1024, device="cpu")

    # Empty file
    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")
    res_empty = predictor.predict(empty_file)
    assert res_empty.status == "retake"
    assert "empty" in (res_empty.retake_reason or "").lower()

    # Oversized file (> 1024 bytes)
    big_file = tmp_path / "big.png"
    big_img = Image.new("RGB", (512, 512), color=(40, 120, 40))
    big_img.save(big_file, format="PNG")
    # Write > 1024 bytes explicitly by saving uncompressed BMP or noisy PNG
    rng = np.random.default_rng(9)
    noisy_png = tmp_path / "noisy.png"
    Image.fromarray(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)).save(noisy_png)
    res_big = predictor.predict(noisy_png)
    assert res_big.status == "retake"
    assert "limit" in (res_big.retake_reason or "").lower()

    # BMP file disguised with .jpg extension must be rejected by magic-byte format check
    bmp_disguised = tmp_path / "disguised.jpg"
    small_img = Image.new("RGB", (16, 16), color=(10, 100, 10))
    small_img.save(bmp_disguised, format="BMP")
    res_fmt = predictor.predict(bmp_disguised)
    assert res_fmt.status == "retake"
    assert "unsupported image format" in (res_fmt.retake_reason or "").lower()
