"""Reproducible PyTorch training pipeline for plant disease classification."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.models import EfficientNet_V2_S_Weights

from src.ml.preprocessing import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_transform,
    get_train_transform,
    load_image_rgb,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ARCHITECTURE = "efficientnet_v2_s"


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Auto-detect the best available compute device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def discover_dataset(
    data_dir: Path,
    max_samples_per_class: int | None = None,
) -> Tuple[List[Path], List[int], List[str], Dict[str, int]]:
    """Discover class folders containing direct image files under data_dir.

    Skips nested container directories (e.g. PlantVillage/PlantVillage) that hold
    zero direct image files to prevent duplicate counting.
    """
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = []
    for entry in sorted(data_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name == data_dir.name:
            continue
        images = sorted(
            p for p in entry.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        if images:
            class_dirs.append((entry.name, images))

    if not class_dirs:
        raise ValueError(f"No valid class image folders found in: {data_dir}")

    paths: List[Path] = []
    labels: List[int] = []
    class_names: List[str] = []
    class_counts: Dict[str, int] = {}

    for class_idx, (class_name, images) in enumerate(class_dirs):
        selected = images[:max_samples_per_class] if max_samples_per_class else images
        class_names.append(class_name)
        class_counts[class_name] = len(selected)
        paths.extend(selected)
        labels.extend([class_idx] * len(selected))

    return paths, labels, class_names, class_counts


def create_stratified_splits(
    paths: Sequence[Path],
    labels: Sequence[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Tuple[List[Path], List[int]], Tuple[List[Path], List[int]], Tuple[List[Path], List[int]]]:
    """Create stratified train/val/test splits preserving class proportions."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    paths_list = list(paths)
    labels_list = list(labels)

    x_train, x_temp, y_train, y_temp = train_test_split(
        paths_list,
        labels_list,
        train_size=train_ratio,
        random_state=seed,
        stratify=labels_list,
    )

    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        train_size=val_fraction_of_temp,
        random_state=seed,
        stratify=y_temp,
    )

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


class PlantDiseaseDataset(Dataset):
    """PyTorch Dataset backed by shared RGB/EXIF-safe preprocessing."""

    def __init__(self, paths: Sequence[Path], labels: Sequence[int], transform) -> None:
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = load_image_rgb(self.paths[idx])
        tensor = self.transform(image)
        return tensor, self.labels[idx]


def build_model(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Build an EfficientNetV2-S classifier with optional backbone freezing."""
    weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_v2_s(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def _set_epoch_mode(model: nn.Module, is_train: bool) -> None:
    """Set train/eval mode while keeping frozen backbone submodules in eval mode.

    Keeping frozen submodules (especially BatchNorm2d) in .eval() preserves
    pretrained running statistics during head-only training and partial fine-tuning.
    """
    model.train(is_train)
    if is_train and hasattr(model, "features"):
        for submod in model.features.modules():
            params = list(submod.parameters())
            if params and not any(p.requires_grad for p in params):
                submod.eval()


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float, List[int], List[int]]:
    """Run one training or evaluation epoch and return loss, accuracy, targets, and preds."""
    is_train = optimizer is not None
    _set_epoch_mode(model, is_train)

    total_loss = 0.0
    total_samples = 0
    all_targets: List[int] = []
    all_preds: List[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = accuracy_score(all_targets, all_preds) if all_targets else 0.0
    return avg_loss, float(acc), all_targets, all_preds


def compute_test_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> Dict:
    """Compute overall accuracy, macro F1, per-class recall, and confusion matrix."""
    label_indices = list(range(len(class_names)))
    recalls = recall_score(
        y_true,
        y_pred,
        labels=label_indices,
        average=None,
        zero_division=0,
    )
    return {
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_recall": {
            name: float(rec) for name, rec in zip(class_names, recalls)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=label_indices
        ).tolist(),
    }


def export_artifacts(
    artifacts_dir: Path,
    model: nn.Module,
    class_names: Sequence[str],
    metrics_payload: Dict,
) -> Tuple[Path, Path, Path]:
    """Export model checkpoint, class_names.json, and eval_metrics.json."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / "plant_disease_model.pth"
    class_names_path = artifacts_dir / "class_names.json"
    metrics_path = artifacts_dir / "eval_metrics.json"

    checkpoint = {
        "architecture": ARCHITECTURE,
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "image_size": list(IMAGE_SIZE),
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "model_state_dict": model.state_dict(),
    }
    torch.save(checkpoint, model_path)

    class_names_path.write_text(
        json.dumps(list(class_names), indent=2) + "\n",
        encoding="utf-8",
    )
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    return model_path, class_names_path, metrics_path


def train_pipeline(
    data_dir: Path,
    artifacts_dir: Path,
    epochs: int = 5,
    unfreeze_epochs: int = 0,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    num_workers: int = 0,
    max_samples_per_class: int | None = None,
    pretrained: bool = True,
) -> Dict:
    """Run the full dataset split, training, test evaluation, and artifact export."""
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    paths, labels, class_names, class_counts = discover_dataset(
        data_dir, max_samples_per_class=max_samples_per_class
    )
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = create_stratified_splits(
        paths, labels, seed=seed
    )
    print(
        f"Discovered {len(paths)} images across {len(class_names)} classes "
        f"(train={len(x_train)}, val={len(x_val)}, test={len(x_test)})"
    )

    train_ds = PlantDiseaseDataset(x_train, y_train, transform=get_train_transform())
    val_ds = PlantDiseaseDataset(x_val, y_val, transform=get_eval_transform())
    test_ds = PlantDiseaseDataset(x_test, y_test, transform=get_eval_transform())

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    model = build_model(
        num_classes=len(class_names),
        pretrained=pretrained,
        freeze_backbone=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, _, _ = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc, _, _ = _run_epoch(model, val_loader, criterion, device, optimizer=None)
        history["train_loss"].append(tr_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        print(
            f"[Head Epoch {epoch}/{epochs}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    if unfreeze_epochs > 0:
        for param in model.features[-2:].parameters():
            param.requires_grad = True
        ft_optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr * 0.1,
            weight_decay=1e-4,
        )
        for epoch in range(1, unfreeze_epochs + 1):
            tr_loss, tr_acc, _, _ = _run_epoch(
                model, train_loader, criterion, device, optimizer=ft_optimizer
            )
            val_loss, val_acc, _, _ = _run_epoch(
                model, val_loader, criterion, device, optimizer=None
            )
            history["train_loss"].append(tr_loss)
            history["train_accuracy"].append(tr_acc)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_acc)
            print(
                f"[Fine-Tune Epoch {epoch}/{unfreeze_epochs}] "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_loss, _, y_true, y_pred = _run_epoch(model, test_loader, criterion, device, optimizer=None)
    test_metrics = compute_test_metrics(y_true, y_pred, class_names)
    print(
        f"Test Evaluation: loss={test_loss:.4f} "
        f"accuracy={test_metrics['overall_accuracy']:.4f} "
        f"macro_f1={test_metrics['macro_f1']:.4f}"
    )

    metrics_payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "architecture": ARCHITECTURE,
        "pretrained": pretrained,
        "device": str(device),
        "seed": seed,
        "epochs": epochs,
        "unfreeze_epochs": unfreeze_epochs,
        "splits": {
            "train": len(x_train),
            "val": len(x_val),
            "test": len(x_test),
            "total": len(paths),
        },
        "class_counts": class_counts,
        "test_loss": float(test_loss),
        **test_metrics,
        "training_history": history,
    }

    model_path, class_names_path, metrics_path = export_artifacts(
        artifacts_dir=artifacts_dir,
        model=model,
        class_names=class_names,
        metrics_payload=metrics_payload,
    )
    print(f"Saved artifacts: {model_path}, {class_names_path}, {metrics_path}")
    return metrics_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNetV2-S on PlantVillage.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_PROJECT_ROOT / "PlantVillage",
        help="Path to PlantVillage root directory.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=_PROJECT_ROOT / "artifacts",
        help="Directory to write model weights, class_names.json, and eval_metrics.json.",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Head training epochs.")
    parser.add_argument(
        "--unfreeze-epochs",
        type=int,
        default=0,
        help="Optional fine-tuning epochs with top backbone blocks unfrozen.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=None,
        help="Optional per-class sample cap for fast dry runs.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained backbone weights.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    train_pipeline(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
        unfreeze_epochs=args.unfreeze_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        num_workers=args.num_workers,
        max_samples_per_class=args.max_samples_per_class,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
