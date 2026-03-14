"""
train_model.py - Local Training Pipeline for AI Ultra Eye Disease Diagnostic System

Usage:
    python train_model.py --data_dir dataset --epochs 30 --batch_size 32
    python train_model.py --data_dir dataset --epochs 50 --model resnet50

Supports:
    - EfficientNet-B0 (default) or ResNet-50 backbone
    - Multi-class classification with softmax
    - Data augmentation (flip, rotate, brightness, zoom, Gaussian noise)
    - 70/15/15 train/val/test split
    - Saves best model to model/ folder
    - Generates training metrics and Grad-CAM samples
"""

import os
import argparse
import json
import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms, models
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IMG_SIZE = 224
DEFAULT_CLASSES = [
    "normal",
    "diabetic_retinopathy",
    "glaucoma",
    "macular_degeneration",
    "cataract",
]
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class EyeDiseaseDataset(Dataset):
    """Custom dataset for eye disease images organized in class folders."""

    def __init__(self, data_dir: str, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        self.class_names = []

        # Discover classes from subdirectories
        for class_dir in sorted(self.data_dir.iterdir()):
            if class_dir.is_dir() and not class_dir.name.startswith("."):
                self.class_names.append(class_dir.name)

        if not self.class_names:
            raise ValueError(f"No class directories found in {data_dir}")

        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        # Collect all image paths
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        for class_name, idx in self.class_to_idx.items():
            class_path = self.data_dir / class_name
            for img_path in class_path.iterdir():
                if img_path.suffix.lower() in valid_extensions:
                    self.samples.append((str(img_path), idx))

        print(f"Found {len(self.samples)} images in {len(self.class_names)} classes:")
        for name in self.class_names:
            count = sum(1 for s in self.samples if s[1] == self.class_to_idx[name])
            print(f"  {name}: {count} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ---------------------------------------------------------------------------
# Data Augmentation
# ---------------------------------------------------------------------------
def get_train_transforms():
    """Training transforms with augmentation."""
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_val_transforms():
    """Validation/test transforms without augmentation."""
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------
def build_model(num_classes: int, backbone: str = "efficientnet_b0", pretrained: bool = True) -> nn.Module:
    """
    Build a CNN model for multi-class eye disease classification.

    Parameters
    ----------
    num_classes : int
        Number of disease classes.
    backbone : str
        'efficientnet_b0' or 'resnet50'.
    pretrained : bool
        Use ImageNet pretrained weights.

    Returns
    -------
    nn.Module
        The classification model.
    """
    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
    elif backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}. Use 'efficientnet_b0' or 'resnet50'.")

    return model


def get_target_layer(model: nn.Module, backbone: str):
    """Get the target layer for Grad-CAM visualization."""
    if backbone == "efficientnet_b0":
        return model.features[-1]
    elif backbone == "resnet50":
        return model.layer4[-1]
    raise ValueError(f"Unknown backbone: {backbone}")


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch and return average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """Validate and return average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# ---------------------------------------------------------------------------
# Evaluation & Visualization
# ---------------------------------------------------------------------------
def evaluate_and_plot(model, test_loader, class_names, device, save_dir="model"):
    """Run full evaluation on test set and save metrics."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Classification Report
    display_names = [n.replace("_", " ").title() for n in class_names]
    report = classification_report(all_labels, all_preds, target_names=display_names)
    print("\nClassification Report:")
    print(report)

    report_path = os.path.join(save_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_dir}/confusion_matrix.png")


def plot_training_history(history: dict, save_dir: str = "model"):
    """Plot and save training/validation loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Train Loss", color="#2196F3")
    ax1.plot(history["val_loss"], label="Val Loss", color="#F44336")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], label="Train Accuracy", color="#2196F3")
    ax2.plot(history["val_acc"], label="Val Accuracy", color="#F44336")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_history.png"), dpi=150)
    plt.close()
    print(f"Training history saved to {save_dir}/training_history.png")


# ---------------------------------------------------------------------------
# Main Training Script
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train AI Ultra Eye Disease Model")
    parser.add_argument("--data_dir", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--model", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained weights")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    args = parser.parse_args()

    print("=" * 60)
    print("  AI Ultra Eye Disease Diagnostic System - Training")
    print("=" * 60)
    print(f"  Backbone:    {args.model}")
    print(f"  Dataset:     {args.data_dir}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch Size:  {args.batch_size}")
    print(f"  LR:          {args.lr}")
    print("=" * 60)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset
    full_dataset = EyeDiseaseDataset(args.data_dir, transform=None)
    class_names = full_dataset.class_names
    num_classes = len(class_names)
    print(f"\nNumber of classes: {num_classes}")

    # Split: 70% train, 15% val, 15% test
    total = len(full_dataset)
    train_size = int(0.70 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Apply transforms
    train_dataset.dataset = EyeDiseaseDataset(args.data_dir, transform=get_train_transforms())
    val_dataset_with_transform = EyeDiseaseDataset(args.data_dir, transform=get_val_transforms())
    test_dataset_with_transform = EyeDiseaseDataset(args.data_dir, transform=get_val_transforms())

    # Use subset indices
    train_loader = DataLoader(
        torch.utils.data.Subset(
            EyeDiseaseDataset(args.data_dir, transform=get_train_transforms()),
            train_dataset.indices,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(val_dataset_with_transform, val_dataset.indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        torch.utils.data.Subset(test_dataset_with_transform, test_dataset.indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    print(f"Train: {train_size} | Val: {val_size} | Test: {test_size}")

    # Model
    model = build_model(num_classes, backbone=args.model, pretrained=args.pretrained)
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    # Training
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(args.epochs):
        print(f"\nEpoch [{epoch + 1}/{args.epochs}]")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%"
            f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
            f" | LR: {current_lr:.6f}"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = str(MODEL_DIR / "eye_disease_model.pth")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "num_classes": num_classes,
                    "backbone": args.model,
                    "best_val_acc": best_val_acc,
                    "epoch": epoch + 1,
                },
                save_path,
            )
            print(f"  Best model saved (Val Acc: {best_val_acc:.2f}%)")

    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.2f}%")

    # Plot training history
    plot_training_history(history)

    # Load best model for evaluation
    checkpoint = torch.load(str(MODEL_DIR / "eye_disease_model.pth"), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Evaluate on test set
    print("\nEvaluating on test set...")
    evaluate_and_plot(model, test_loader, class_names, device)

    # Save training config
    config = {
        "backbone": args.model,
        "num_classes": num_classes,
        "class_names": class_names,
        "img_size": IMG_SIZE,
        "best_val_accuracy": best_val_acc,
        "epochs_trained": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "trained_at": datetime.datetime.now().isoformat(),
    }
    with open(str(MODEL_DIR / "training_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("\nAll artifacts saved to model/ directory.")
    print("You can now run the prediction server with: python app.py")


if __name__ == "__main__":
    main()
