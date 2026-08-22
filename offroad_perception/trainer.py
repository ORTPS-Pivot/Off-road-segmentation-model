"""
Trainer module for Off-Road Terrain Perception pipeline.
Executes training driven by declarative YAML configuration.
"""

import os
from pathlib import Path
from typing import Optional, Union, Dict, Any
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config, load_config
from .taxonomy import CANONICAL_CLASS_WEIGHTS, CANONICAL_NUM_CLASSES
from .dataset import MaskDataset, get_transforms
from .models.factory import build_model
from .metrics import compute_iou, compute_pixel_accuracy, compute_dice


class Trainer:
    """Pipeline Trainer managing model execution, validation, and artifact saving."""

    def __init__(self, config_or_path: Optional[Union[Config, str, Path, Dict[str, Any]]] = None):
        if isinstance(config_or_path, Config):
            self.config = config_or_path
        else:
            self.config = load_config(config_or_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train(self) -> Dict[str, Any]:
        """Run complete model training workflow."""
        cfg = self.config
        print(f"Using device: {self.device}")

        # Resolve paths
        repo_dir = Path(__file__).resolve().parent.parent
        train_path = Path(cfg.dataset.train_dir)
        val_path = Path(cfg.dataset.val_dir)
        reports_path = Path(cfg.output.reports_dir)

        train_dir = train_path if train_path.is_absolute() else repo_dir / train_path
        val_dir = val_path if val_path.is_absolute() else repo_dir / val_path
        output_dir = reports_path if reports_path.is_absolute() else repo_dir / reports_path
        output_dir.mkdir(parents=True, exist_ok=True)

        # Transforms & Datasets
        train_img_transform, train_mask_transform = get_transforms(cfg, is_train=True)
        val_img_transform, val_mask_transform = get_transforms(cfg, is_train=False)

        train_set = MaskDataset(train_dir, transform=train_img_transform, mask_transform=train_mask_transform)
        val_set = MaskDataset(val_dir, transform=val_img_transform, mask_transform=val_mask_transform)

        print(f"Training samples: {len(train_set)}")
        print(f"Validation samples: {len(val_set)}")

        if len(train_set) == 0:
            print(f"[Trainer Warning] No training images found in '{train_dir}'.")
            return {"error": "Dataset empty"}

        batch_size = cfg.training.batch_size
        num_workers = cfg.training.get("num_workers", 2) if torch.cuda.is_available() else 0

        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=torch.cuda.is_available()
        )
        val_loader = DataLoader(
            val_set, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=torch.cuda.is_available()
        )

        # Build Model & Backbone
        model, backbone = build_model(cfg)
        model = model.to(self.device)
        if backbone is not None:
            backbone = backbone.to(self.device)

        # Loss & Optimizer
        class_weights = cfg.training.get("class_weights", CANONICAL_CLASS_WEIGHTS)
        weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
        loss_fn = nn.CrossEntropyLoss(weight=weights_tensor)

        lr = cfg.training.learning_rate
        opt_type = cfg.training.get("optimizer", "AdamW").lower()
        if opt_type == "adamw":
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        elif opt_type == "sgd":
            momentum = cfg.training.get("momentum", 0.9)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        use_cuda_amp = cfg.training.get("use_amp", True) and torch.cuda.is_available()
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

        epochs = cfg.training.epochs
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_iou": [],
            "val_acc": [],
        }

        print(f"\nStarting training for {epochs} epochs...")

        for epoch in range(epochs):
            model.train()
            train_losses = []

            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
            for imgs, labels in train_pbar:
                imgs = imgs.to(self.device)
                labels = labels.to(self.device).squeeze(1).long()

                optimizer.zero_grad()

                if backbone is not None:
                    with torch.no_grad():
                        tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]
                    with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                        logits = model(tokens)
                        outputs = F.interpolate(
                            logits, size=imgs.shape[2:], mode="bilinear", align_corners=False
                        )
                        loss = loss_fn(outputs, labels)
                else:
                    with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                        outputs = model(imgs)
                        if isinstance(outputs, dict):
                            outputs = outputs.get("out", outputs)
                        loss = loss_fn(outputs, labels)

                if use_cuda_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                train_losses.append(loss.item())
                train_pbar.set_postfix(loss=f"{loss.item():.4f}")

            # Validation
            model.eval()
            val_losses = []
            val_ious = []
            val_accs = []

            with torch.no_grad():
                for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                    imgs = imgs.to(self.device)
                    labels = labels.to(self.device).squeeze(1).long()

                    if backbone is not None:
                        tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]
                        logits = model(tokens)
                        outputs = F.interpolate(
                            logits, size=imgs.shape[2:], mode="bilinear", align_corners=False
                        )
                    else:
                        outputs = model(imgs)
                        if isinstance(outputs, dict):
                            outputs = outputs.get("out", outputs)

                    loss = loss_fn(outputs, labels)
                    val_losses.append(loss.item())

                    iou, _ = compute_iou(outputs, labels, num_classes=CANONICAL_NUM_CLASSES, return_per_class=True)
                    acc = compute_pixel_accuracy(outputs, labels)

                    val_ious.append(iou)
                    val_accs.append(acc)

            train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            val_loss = float(np.mean(val_losses)) if val_losses else 0.0
            val_iou = float(np.nanmean(val_ious)) if val_ious else 0.0
            val_acc = float(np.mean(val_accs)) if val_accs else 0.0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_iou"].append(val_iou)
            history["val_acc"].append(val_acc)

            print(
                f"\nEpoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val IoU: {val_iou:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

        # Save checkpoint
        ckpt_setting = Path(cfg.model.get("checkpoint_path", "segmentation_head.pth"))
        checkpoint_path = ckpt_setting if ckpt_setting.is_absolute() else repo_dir / ckpt_setting
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
        print(f"\nModel checkpoint saved to '{checkpoint_path}'")

        # Save metrics summary file
        metrics_file = output_dir / "metrics.txt"
        with open(metrics_file, "w") as f:
            f.write("TRAINING REPORT\n\n")
            for i in range(len(history["train_loss"])):
                f.write(
                    f"Epoch {i+1}\n"
                    f"Train Loss: {history['train_loss'][i]:.4f}\n"
                    f"Val Loss: {history['val_loss'][i]:.4f}\n"
                    f"Val IoU: {history['val_iou'][i]:.4f}\n"
                    f"Val Acc: {history['val_acc'][i]:.4f}\n\n"
                )
        print(f"Saved metrics report to '{metrics_file}'")

        return history


def train_model(config_or_path: Optional[Union[Config, str, Path, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Utility entry point for running model training."""
    trainer = Trainer(config_or_path)
    return trainer.train()
