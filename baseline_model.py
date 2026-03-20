"""
Naive baseline for prostate tissue grading:
Patch-level classification + Slide-level majority voting.

Expected CSV columns:
1. patch_path
2. label
3. slide_id

Classes:
- G3
- G4
- G5
- normal
- stroma
"""

import argparse
import gc
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


CLASS_NAMES = ["G3", "G4", "G5", "normal", "stroma"]


@dataclass
class EpochMetrics:
    train_loss: float
    train_patch_acc: float
    val_patch_acc: float
    val_slide_acc: float


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


class ProstatePatchDataset(Dataset):
    """Dataset for patch-level classification with slide tracking."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        label_to_idx: Dict[str, int],
        transform: transforms.Compose = None,
    ) -> None:
        self.df = dataframe.reset_index(drop=True).copy()
        self.label_to_idx = label_to_idx
        self.transform = transform

        required_cols = {"patch_path", "label", "slide_id"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns in CSV: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        patch_path = str(row["patch_path"])
        label_str = str(row["label"])
        slide_id = str(row["slide_id"])

        image = Image.open(patch_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = self.label_to_idx[label_str]
        return image, label, slide_id


def get_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return train and validation transforms."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            normalize,
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return train_transform, val_transform


def create_dataloaders(
    train_csv_path: str = None,
    test_csv_path: str = None,
    csv_path: str = None,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.2,
    seed: int = 42,
    image_size: int = 224,
) -> Tuple[DataLoader, DataLoader, Dict[str, int], Dict[int, str]]:
    """
    Create train/test dataloaders.

    Priority:
    1) If train_csv_path and test_csv_path are provided, use them directly.
    2) Otherwise, fallback to single CSV + random split (legacy mode).
    """

    def _validate_df(df: pd.DataFrame, source_name: str) -> None:
        required_cols = {"patch_path", "label", "slide_id"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{source_name} is missing columns: {sorted(missing)}")

        unknown_labels = sorted(set(df["label"].astype(str).unique()) - set(CLASS_NAMES))
        if unknown_labels:
            raise ValueError(
                f"Unknown labels in {source_name}: {unknown_labels}. Expected: {CLASS_NAMES}"
            )

    if train_csv_path and test_csv_path:
        train_df = pd.read_csv(train_csv_path)
        val_df = pd.read_csv(test_csv_path)
        _validate_df(train_df, "train CSV")
        _validate_df(val_df, "test CSV")
    else:
        if csv_path is None:
            raise ValueError(
                "Please provide either --train-csv-path and --test-csv-path, or --csv-path"
            )

        df = pd.read_csv(csv_path)
        _validate_df(df, "dataset CSV")

        # Legacy mode: deterministic random split when explicit train/test CSVs are unavailable.
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        split_idx = int(len(df) * (1 - val_split))
        train_df = df.iloc[:split_idx].reset_index(drop=True)
        val_df = df.iloc[split_idx:].reset_index(drop=True)

    label_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    idx_to_label = {i: name for name, i in label_to_idx.items()}

    train_tf, val_tf = get_transforms(image_size=image_size)

    train_dataset = ProstatePatchDataset(train_df, label_to_idx=label_to_idx, transform=train_tf)
    val_dataset = ProstatePatchDataset(val_df, label_to_idx=label_to_idx, transform=val_tf)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )

    return train_loader, val_loader, label_to_idx, idx_to_label


def build_model(num_classes: int = 5) -> nn.Module:
    """Build ResNet50 and replace final fc layer."""
    # Required by task: torchvision.models.resnet50(pretrained=True)
    model = models.resnet50(pretrained=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    accum_steps: int = 1,
) -> Tuple[float, float]:
    """Train one epoch with optional gradient accumulation.

    When *accum_steps* > 1 the effective batch size becomes
    ``loader.batch_size * accum_steps`` while actual per-step memory
    usage stays at ``loader.batch_size``.
    """
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()

    num_batches = len(loader)
    pbar = tqdm(enumerate(loader), total=num_batches, desc="  Training", leave=False)
    for step, (images, labels, _slide_ids) in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels) / accum_steps
        loss.backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == num_batches:
            optimizer.step()
            optimizer.zero_grad()

        batch_size = labels.size(0)
        running_loss += loss.item() * accum_steps * batch_size

        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        pbar.set_postfix(loss=f"{running_loss / max(total, 1):.4f}", acc=f"{correct / max(total, 1):.4f}")

    pbar.close()
    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_with_majority_voting(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Compute:
    1) Patch-level accuracy
    2) Slide-level accuracy using majority voting over patch predictions

    Majority voting logic:
    - Group all patch predictions by slide_id
    - For each slide_id, select the most frequent predicted class as the slide prediction
    - Compare this slide prediction against the slide true class
    """
    model.eval()

    patch_correct = 0
    patch_total = 0

    slide_to_pred_labels: Dict[str, List[int]] = defaultdict(list)
    slide_to_true_labels: Dict[str, List[int]] = defaultdict(list)

    for images, labels, slide_ids in tqdm(loader, desc="  Validating", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        preds = torch.argmax(logits, dim=1)

        patch_correct += (preds == labels).sum().item()
        patch_total += labels.size(0)

        preds_cpu = preds.cpu().tolist()
        labels_cpu = labels.cpu().tolist()

        for sid, true_lbl, pred_lbl in zip(slide_ids, labels_cpu, preds_cpu):
            slide_to_true_labels[str(sid)].append(int(true_lbl))
            slide_to_pred_labels[str(sid)].append(int(pred_lbl))

    patch_acc = patch_correct / max(patch_total, 1)

    slide_correct = 0
    slide_total = 0

    for sid, pred_list in slide_to_pred_labels.items():
        # Most frequent patch prediction -> slide prediction.
        slide_pred = Counter(pred_list).most_common(1)[0][0]

        # Robust to rare annotation noise: use majority true label for this slide.
        true_list = slide_to_true_labels[sid]
        slide_true = Counter(true_list).most_common(1)[0][0]

        slide_correct += int(slide_pred == slide_true)
        slide_total += 1

    slide_acc = slide_correct / max(slide_total, 1)
    return patch_acc, slide_acc


def run_training(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, label_to_idx, idx_to_label = create_dataloaders(
        train_csv_path=args.train_csv_path,
        test_csv_path=args.test_csv_path,
        csv_path=args.csv_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        seed=args.seed,
        image_size=args.image_size,
    )

    print(f"Device: {device}")
    print(f"Classes: {label_to_idx}")
    print(f"Train patches: {len(train_loader.dataset)}")
    print(f"Test patches: {len(val_loader.dataset)}")

    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_slide_acc = -1.0
    history: List[EpochMetrics] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_patch_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            accum_steps=args.gradient_accum_steps,
        )

        val_patch_acc, val_slide_acc = validate_with_majority_voting(
            model=model,
            loader=val_loader,
            device=device,
        )

        history.append(
            EpochMetrics(
                train_loss=train_loss,
                train_patch_acc=train_patch_acc,
                val_patch_acc=val_patch_acc,
                val_slide_acc=val_slide_acc,
            )
        )

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Patch Acc: {train_patch_acc:.4f} | "
            f"Test Patch Acc: {val_patch_acc:.4f} | "
            f"Test Slide Acc (majority voting): {val_slide_acc:.4f}"
        )

        if val_slide_acc > best_slide_acc:
            best_slide_acc = val_slide_acc
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_slide_acc": best_slide_acc,
                "label_to_idx": label_to_idx,
                "idx_to_label": idx_to_label,
            }
            torch.save(ckpt, args.save_path)

        # 主动回收内存，防止长时间训练中内存持续增长
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("=" * 80)
    print(f"Best Test Slide Acc (majority voting): {best_slide_acc:.4f}")
    print(f"Best model saved to: {args.save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prostate patch classification baseline with slide majority voting"
    )
    parser.add_argument("--train-csv-path", type=str, default=None)
    parser.add_argument("--test-csv-path", type=str, default=None)
    parser.add_argument("--csv-path", type=str, default="dataset.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--gradient-accum-steps", type=int, default=2,
                        help="Gradient accumulation steps. Effective batch size = batch_size * accum_steps")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=str, default="best_resnet50_patch_majority_vote.pth")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(args)
