"""Inference, input quality gating, abstention, and Grad-CAM explainability."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torchvision import models

from src.ml.preprocessing import (
    IMAGE_SIZE,
    ImageSource,
    get_eval_transform,
    load_image_rgb,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = _PROJECT_ROOT / "artifacts" / "plant_disease_model.pth"
DEFAULT_CLASS_NAMES_PATH = _PROJECT_ROOT / "artifacts" / "class_names.json"

ABSTAIN_LABEL = "Uncertain / Possible non-leaf or unsupported disease"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
_UNSET = object()


@dataclass
class QualityCheckResult:
    """Result of pre-inference image quality validation."""

    passed: bool
    reason: Optional[str] = None
    laplacian_variance: float = 0.0
    mean_brightness: float = 0.0
    contrast_std: float = 0.0
    dimensions: Tuple[int, int] = (0, 0)


@dataclass
class PredictionResult:
    """Structured inference response including quality gate and Grad-CAM overlay."""

    status: Literal["ok", "retake", "abstain"]
    predicted_class: Optional[str]
    confidence: float
    top_k: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    gradcam_image: Optional[Image.Image] = None
    retake_reason: Optional[str] = None


def validate_image_source(
    source: Union[ImageSource, bytes, bytearray],
    max_file_bytes: int = MAX_UPLOAD_BYTES,
) -> Image.Image:
    """Validate file size, actual image format, and stream integrity, returning RGB Image."""
    if isinstance(source, Image.Image):
        return load_image_rgb(source)

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        size = path.stat().st_size
        if size == 0:
            raise ValueError("Uploaded file is empty (0 bytes).")
        if size > max_file_bytes:
            raise ValueError(
                f"Uploaded file ({size / (1024 * 1024):.1f} MB) exceeds the "
                f"{max_file_bytes // (1024 * 1024)} MB limit."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read(max_file_bytes + 1)
        if hasattr(source, "seek"):
            source.seek(0)

    if not raw_bytes:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_file_bytes:
        raise ValueError(
            f"Uploaded file exceeds the {max_file_bytes // (1024 * 1024)} MB limit."
        )

    with Image.open(io.BytesIO(raw_bytes)) as probe:
        if probe.format not in ALLOWED_IMAGE_FORMATS:
            raise ValueError(
                f"Unsupported image format ({probe.format or 'unknown'}). "
                "Please upload a valid JPEG or PNG image."
            )
        probe.verify()

    return load_image_rgb(io.BytesIO(raw_bytes))


def _build_inference_model(architecture: str, num_classes: int) -> nn.Module:
    """Instantiate the inference backbone architecture without downloading weights."""
    if architecture != "efficientnet_v2_s":
        raise ValueError(f"Unsupported model architecture: {architecture}")

    model = models.efficientnet_v2_s(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def _resolve_device(device: Optional[str | torch.device] = None) -> torch.device:
    """Resolve explicit device or auto-detect CUDA/MPS/CPU."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PlantDiseasePredictor:
    """Loads trained EfficientNetV2-S artifacts and runs gated inference with Grad-CAM."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        class_names_path: str | Path = DEFAULT_CLASS_NAMES_PATH,
        confidence_threshold: float = 0.65,
        entropy_threshold: Optional[float] = 0.85,
        top_k: int = 5,
        max_dimension: int = 4096,
        min_dimension: int = 64,
        max_file_bytes: int = MAX_UPLOAD_BYTES,
        blur_threshold: float = 25.0,
        min_brightness: float = 20.0,
        max_brightness: float = 240.0,
        min_contrast: float = 8.0,
        device: Optional[str | torch.device] = None,
    ) -> None:
        """Initialize predictor and quality/abstention gates.

        Args:
            confidence_threshold: Minimum top-1 softmax probability required to return a
                diagnosis (predictions below this return ``status="abstain"``).
            entropy_threshold: Maximum allowed normalized Shannon entropy
                (``H(p) / log(num_classes)`` in ``[0, 1]``). Predictions with diffuse
                probability mass exceeding this threshold return ``status="abstain"`` to
                reject out-of-distribution inputs; set to ``None`` to disable entropy gating.
            max_file_bytes: Maximum allowed uploaded file size in bytes (default 10 MB).
        """
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.top_k = top_k
        self.max_dimension = max_dimension
        self.min_dimension = min_dimension
        self.max_file_bytes = max_file_bytes
        self.blur_threshold = blur_threshold
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_contrast = min_contrast
        self.device = _resolve_device(device)

        self.class_names: List[str] = self._load_class_names(self.class_names_path)
        self.model, self.image_size = self._load_model(self.model_path, self.class_names)
        self.transform = get_eval_transform(image_size=self.image_size)
        self.target_layer = self.model.features[-1]

    @staticmethod
    def _load_class_names(path: Path) -> List[str]:
        if not path.is_file():
            raise FileNotFoundError(f"Class names file not found: {path}")
        class_names = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(class_names, list) or not class_names:
            raise ValueError(f"Invalid class names list in: {path}")
        return [str(name) for name in class_names]

    def _load_model(
        self, model_path: Path, class_names: List[str]
    ) -> Tuple[nn.Module, Tuple[int, int]]:
        if not model_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        architecture = checkpoint.get("architecture", "efficientnet_v2_s")
        num_classes = int(checkpoint.get("num_classes", len(class_names)))
        if num_classes != len(class_names):
            raise ValueError(
                f"Checkpoint num_classes ({num_classes}) does not match "
                f"class_names.json count ({len(class_names)})."
            )

        raw_size = checkpoint.get("image_size", list(IMAGE_SIZE))
        image_size = (int(raw_size[0]), int(raw_size[1]))

        model = _build_inference_model(architecture, num_classes)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model, image_size

    def check_image_quality(self, rgb_image: Image.Image) -> QualityCheckResult:
        """Validate dimensions, blur (Laplacian variance), brightness, and contrast."""
        width, height = rgb_image.size
        if width < self.min_dimension or height < self.min_dimension:
            return QualityCheckResult(
                passed=False,
                reason=(
                    f"Image dimensions ({width}x{height}) are below minimum "
                    f"({self.min_dimension}px)."
                ),
                dimensions=(width, height),
            )

        if max(width, height) > self.max_dimension:
            return QualityCheckResult(
                passed=False,
                reason=(
                    f"Image dimensions ({width}x{height}) exceed maximum allowed "
                    f"({self.max_dimension}px)."
                ),
                dimensions=(width, height),
            )

        gray = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2GRAY)
        mean_brightness = float(gray.mean())
        contrast_std = float(gray.std())
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if contrast_std < 1.0:
            return QualityCheckResult(
                passed=False,
                reason="Image lacks visual detail (blank or uniform surface). Please retake.",
                laplacian_variance=laplacian_var,
                mean_brightness=mean_brightness,
                contrast_std=contrast_std,
                dimensions=(width, height),
            )

        if mean_brightness < self.min_brightness:
            return QualityCheckResult(
                passed=False,
                reason="Image is too dark (underexposed). Please capture in better lighting.",
                laplacian_variance=laplacian_var,
                mean_brightness=mean_brightness,
                contrast_std=contrast_std,
                dimensions=(width, height),
            )

        if mean_brightness > self.max_brightness:
            return QualityCheckResult(
                passed=False,
                reason="Image is overexposed (washed out). Please reduce glare or direct light.",
                laplacian_variance=laplacian_var,
                mean_brightness=mean_brightness,
                contrast_std=contrast_std,
                dimensions=(width, height),
            )

        if contrast_std < self.min_contrast:
            return QualityCheckResult(
                passed=False,
                reason="Image lacks contrast or leaf detail. Please retake.",
                laplacian_variance=laplacian_var,
                mean_brightness=mean_brightness,
                contrast_std=contrast_std,
                dimensions=(width, height),
            )

        if laplacian_var < self.blur_threshold:
            return QualityCheckResult(
                passed=False,
                reason=(
                    f"Image is too blurry (sharpness score {laplacian_var:.1f} < "
                    f"{self.blur_threshold:.1f}). Please hold steady and retake."
                ),
                laplacian_variance=laplacian_var,
                mean_brightness=mean_brightness,
                contrast_std=contrast_std,
                dimensions=(width, height),
            )

        return QualityCheckResult(
            passed=True,
            laplacian_variance=laplacian_var,
            mean_brightness=mean_brightness,
            contrast_std=contrast_std,
            dimensions=(width, height),
        )

    def _compute_gradcam_overlay(
        self,
        rgb_image: Image.Image,
        activations: torch.Tensor,
        target_score: torch.Tensor,
        alpha: float = 0.4,
    ) -> Image.Image:
        """Compute Grad-CAM heatmap overlay on the original RGB image."""
        grads = torch.autograd.grad(
            outputs=target_score,
            inputs=activations,
            retain_graph=False,
            allow_unused=False,
        )[0]

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam_np = cam.squeeze().detach().cpu().numpy()

        max_val = float(cam_np.max()) if cam_np.size else 0.0
        if max_val > 0.0:
            cam_np = cam_np / max_val
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        width, height = rgb_image.size
        cam_resized = cv2.resize(cam_np.astype(np.float32), (width, height))
        heatmap_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
        heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        orig_rgb = np.array(rgb_image, dtype=np.uint8)
        overlay = cv2.addWeighted(orig_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
        return Image.fromarray(overlay)

    def _validate_and_load(self, source: Union[ImageSource, bytes, bytearray]) -> Image.Image:
        """Validate file size, magic-byte format, and integrity, then decode EXIF-safe RGB."""
        return validate_image_source(source, max_file_bytes=self.max_file_bytes)

    def predict(
        self,
        source: Union[ImageSource, bytes, bytearray],
        confidence_threshold: Optional[float] = None,
        entropy_threshold: Any = _UNSET,
    ) -> PredictionResult:
        """Run quality gating, model inference, abstention gating, and Grad-CAM."""
        start_time = time.perf_counter()
        active_confidence_threshold = (
            self.confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        active_entropy_threshold = (
            self.entropy_threshold if entropy_threshold is _UNSET else entropy_threshold
        )

        try:
            rgb_image = self._validate_and_load(source)
        except (FileNotFoundError, OSError, UnidentifiedImageError, ValueError) as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return PredictionResult(
                status="retake",
                predicted_class=None,
                confidence=0.0,
                top_k={},
                latency_ms=latency_ms,
                gradcam_image=None,
                retake_reason=f"Invalid or corrupted image: {exc}",
            )

        quality = self.check_image_quality(rgb_image)
        if not quality.passed:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return PredictionResult(
                status="retake",
                predicted_class=None,
                confidence=0.0,
                top_k={},
                latency_ms=latency_ms,
                gradcam_image=None,
                retake_reason=quality.reason,
            )

        input_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        input_tensor.requires_grad_(True)

        captured: Dict[str, torch.Tensor] = {}

        def _forward_hook(_module, _inputs, output):
            captured["activations"] = output

        hook_handle = self.target_layer.register_forward_hook(_forward_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits[0], dim=0)
                k = min(self.top_k, len(self.class_names))
                top_probs, top_indices = torch.topk(probs, k=k)

                top1_conf = float(top_probs[0].item())
                top1_idx = int(top_indices[0].item())
                top_k_dict = {
                    self.class_names[int(idx.item())]: float(prob.item())
                    for prob, idx in zip(top_probs, top_indices)
                }

                norm_entropy = 0.0
                if len(self.class_names) > 1:
                    entropy = -torch.sum(probs * torch.log(probs.clamp(min=1e-12))).item()
                    norm_entropy = entropy / math.log(len(self.class_names))

                should_abstain = top1_conf < active_confidence_threshold or (
                    active_entropy_threshold is not None
                    and norm_entropy > active_entropy_threshold
                )

                if should_abstain:
                    latency_ms = (time.perf_counter() - start_time) * 1000.0
                    return PredictionResult(
                        status="abstain",
                        predicted_class=ABSTAIN_LABEL,
                        confidence=top1_conf,
                        top_k=top_k_dict,
                        latency_ms=latency_ms,
                        gradcam_image=None,
                        retake_reason=None,
                    )

                gradcam_image = self._compute_gradcam_overlay(
                    rgb_image=rgb_image,
                    activations=captured["activations"],
                    target_score=logits[0, top1_idx],
                )
        finally:
            hook_handle.remove()
            self.model.zero_grad(set_to_none=True)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return PredictionResult(
            status="ok",
            predicted_class=self.class_names[top1_idx],
            confidence=top1_conf,
            top_k=top_k_dict,
            latency_ms=latency_ms,
            gradcam_image=gradcam_image,
            retake_reason=None,
        )
