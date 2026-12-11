"""Model weight download and SHA-256 verification helpers."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Optional, Tuple
import urllib.request

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = _PROJECT_ROOT / "artifacts" / "plant_disease_model.pth"

DEFAULT_MODEL_WEIGHTS_URL = (
    "https://github.com/Janet-Pushpa/Plant-disease-detection/"
    "releases/download/v1.0%2C0/plant_disease_model.pth"
)
DEFAULT_MODEL_WEIGHTS_SHA256 = (
    "1f899b269c3138cf05373d5f4e49d53822bb61a34ca990b6104e3b5b6581b459"
)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(file_path: Path, expected_sha256: str) -> bool:
    """Return True if file_path exists and matches expected_sha256."""
    if not file_path.is_file():
        return False
    return compute_sha256(file_path).lower() == expected_sha256.strip().lower()


def resolve_weights_config(
    url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve and validate weight download URL and SHA-256 checksum."""
    target_url = (url or os.getenv("MODEL_WEIGHTS_URL") or DEFAULT_MODEL_WEIGHTS_URL).strip()
    target_sha = (
        expected_sha256 or os.getenv("MODEL_WEIGHTS_SHA256") or DEFAULT_MODEL_WEIGHTS_SHA256
    ).strip().lower()

    if not target_url.startswith("https://"):
        raise ValueError(
            f"MODEL_WEIGHTS_URL must use https:// for safe weight downloads (got: {target_url!r})."
        )
    if len(target_sha) != 64 or any(c not in "0123456789abcdef" for c in target_sha):
        raise ValueError(
            "MODEL_WEIGHTS_SHA256 must be a valid 64-character hexadecimal SHA-256 digest."
        )
    return target_url, target_sha


def ensure_model_weights(
    model_path: Path = DEFAULT_MODEL_PATH,
    url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    verify_existing: bool = True,
    timeout_seconds: int = 120,
) -> Path:
    """Ensure model weights exist locally, downloading and verifying SHA-256 if missing."""
    target_url, target_sha = resolve_weights_config(url=url, expected_sha256=expected_sha256)

    if model_path.is_file():
        if verify_existing and not verify_sha256(model_path, target_sha):
            actual = compute_sha256(model_path)
            raise ValueError(
                f"Existing model checkpoint at {model_path} failed SHA-256 verification "
                f"(expected {target_sha}, got {actual})."
            )
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = model_path.with_name(f"{model_path.name}.part")
    digest = hashlib.sha256()

    try:
        request = urllib.request.Request(
            target_url,
            headers={"User-Agent": "plant-disease-detection/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            if getattr(response, "status", 200) >= 400:
                raise RuntimeError(f"HTTP {response.status} downloading model weights.")
            with part_path.open("wb") as out_fh:
                while chunk := response.read(1024 * 1024):
                    out_fh.write(chunk)
                    digest.update(chunk)

        actual_sha = digest.hexdigest().lower()
        if actual_sha != target_sha:
            raise ValueError(
                f"Downloaded model weights failed SHA-256 verification "
                f"(expected {target_sha}, got {actual_sha})."
            )

        part_path.replace(model_path)
        return model_path
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify plant_disease_model.pth."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Destination path for the model checkpoint.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Override MODEL_WEIGHTS_URL.",
    )
    parser.add_argument(
        "--sha256",
        type=str,
        default=None,
        help="Override MODEL_WEIGHTS_SHA256.",
    )
    args = parser.parse_args()
    path = ensure_model_weights(
        model_path=args.output,
        url=args.url,
        expected_sha256=args.sha256,
    )
    print(f"Verified model weights ready at: {path}")


if __name__ == "__main__":
    main()
