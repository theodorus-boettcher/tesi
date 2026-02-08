"""Standalone training script for the MVTec AD category router."""

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import yaml

# Add project root to path so we can import router package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from router.classifier import MVTecRouter, MVTEC_CATEGORIES
from router.dataset import MVTecClassificationDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train MVTec AD category router")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(preds, labels, output_path: Path):
    num_classes = len(MVTEC_CATEGORIES)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Router Confusion Matrix")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(MVTEC_CATEGORIES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(MVTEC_CATEGORIES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    # Print counts in cells
    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=7)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {output_path}")


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_dir = Path(cfg["output_dir"])
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Data
    data_cfg = cfg["data"]
    train_ds = MVTecClassificationDataset(
        root=data_cfg["root"],
        split="train",
        image_size=data_cfg["image_size"],
        val_ratio=data_cfg["val_ratio"],
        seed=data_cfg["seed"],
    )
    val_ds = MVTecClassificationDataset(
        root=data_cfg["root"],
        split="val",
        image_size=data_cfg["image_size"],
        val_ratio=data_cfg["val_ratio"],
        seed=data_cfg["seed"],
    )

    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=data_cfg["batch_size"],
        shuffle=True, num_workers=data_cfg["num_workers"],
        pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=data_cfg["batch_size"],
        shuffle=False, num_workers=data_cfg["num_workers"],
        pin_memory=True,
    )

    # Model
    model = MVTecRouter(num_classes=len(MVTEC_CATEGORIES), pretrained=True).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training setup
    train_cfg = cfg["training"]
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    scaler = GradScaler(enabled=(device.type == "cuda"))

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, train_cfg["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_acc, val_preds, val_labels = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start_time
        print(
            f"Epoch {epoch:2d}/{train_cfg['epochs']} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR: {lr:.6f} | {elapsed:.0f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "categories": MVTEC_CATEGORIES,
            }, ckpt_dir / "router_best.pth")
            print(f"  -> New best val accuracy: {val_acc:.4f}")

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.0f}s")
    print(f"Best val accuracy: {best_val_acc:.4f}")

    # Load best model and generate final confusion matrix
    ckpt = torch.load(ckpt_dir / "router_best.pth", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    _, _, final_preds, final_labels = evaluate(model, val_loader, criterion, device)
    plot_confusion_matrix(final_preds, final_labels, output_dir / "confusion_matrix.png")

    # Per-class accuracy
    print("\nPer-class accuracy:")
    for i, cat in enumerate(MVTEC_CATEGORIES):
        mask = final_labels == i
        if mask.sum() > 0:
            acc = (final_preds[mask] == i).mean()
            print(f"  {cat:12s}: {acc:.4f} ({mask.sum()} samples)")


if __name__ == "__main__":
    main()
