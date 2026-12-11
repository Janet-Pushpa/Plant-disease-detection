"""Tests for model weight download and SHA-256 verification."""

import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import pytest

from src.ml.weights import (
    compute_sha256,
    ensure_model_weights,
    resolve_weights_config,
    verify_sha256,
)


class _FakeHTTPResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def test_resolve_weights_config_validates_https_and_hex():
    with pytest.raises(ValueError, match="https://"):
        resolve_weights_config(url="http://example.com/model.pth")

    with pytest.raises(ValueError, match="64-character"):
        resolve_weights_config(expected_sha256="not-a-valid-sha")


def test_ensure_model_weights_verifies_existing_file(tmp_path: Path):
    ckpt = tmp_path / "plant_disease_model.pth"
    payload = b"mock-weights-bytes"
    ckpt.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    assert verify_sha256(ckpt, good_sha) is True
    assert ensure_model_weights(model_path=ckpt, expected_sha256=good_sha) == ckpt

    bad_sha = "0" * 64
    with pytest.raises(ValueError, match="failed SHA-256 verification"):
        ensure_model_weights(model_path=ckpt, expected_sha256=bad_sha)


def test_ensure_model_weights_mock_download_and_mismatch_cleanup(tmp_path: Path, monkeypatch):
    payload = b"verified-checkpoint-content"
    good_sha = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "artifacts" / "plant_disease_model.pth"

    monkeypatch.setenv("MODEL_WEIGHTS_URL", "https://example.com/weights.pth")
    monkeypatch.setenv("MODEL_WEIGHTS_SHA256", good_sha)

    with patch("src.ml.weights.urllib.request.urlopen", return_value=_FakeHTTPResponse(payload)):
        out_path = ensure_model_weights(model_path=dest)

    assert out_path == dest
    assert dest.is_file()
    assert compute_sha256(dest) == good_sha
    assert not dest.with_name(f"{dest.name}.part").exists()

    # Checksum mismatch must fail and delete the temporary .part file
    dest_bad = tmp_path / "artifacts" / "bad_model.pth"
    with patch(
        "src.ml.weights.urllib.request.urlopen",
        return_value=_FakeHTTPResponse(b"corrupted-payload"),
    ):
        with pytest.raises(ValueError, match="failed SHA-256 verification"):
            ensure_model_weights(model_path=dest_bad)

    assert not dest_bad.exists()
    assert not dest_bad.with_name(f"{dest_bad.name}.part").exists()
