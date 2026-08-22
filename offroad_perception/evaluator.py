"""
Evaluator module for Off-Road Terrain Perception pipeline.
Runs inference, calculates uniform class metrics, and outputs perception dashboards.
"""

import os
from pathlib import Path
from typing import Optional, Union, Dict, Any, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config, load_config
from .taxonomy import CANONICAL_CLASS_NAMES, CANONICAL_NUM_CLASSES
from .dataset import MaskDataset, get_transforms
from .models.factory import build_model
from .metrics import compute_iou, compute_pixel_accuracy, compute_dice
from .visualization import mask_to_color, draw_labels, build_dashboard, save_image_rgb


class Evaluator:
    """Evaluation runner producing standardized metrics and multi-panel dashboards."""

    def __init__(
        self,
        config_or_path: Optional[Union[Config, str, Path, Dict[str, Any]]] = None,
        checkpoint_path: Optional[Union[str, Path]] = None
    ):
        if isinstance(config_or_path, Config):
            self.config = config_or_path
        else:
            self.config = load_config(config_or_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = checkpoint_path

    def evaluate(self) -> Dict[str, Any]:
        """Run complete model evaluation workflow."""
        cfg = self.config
        print(f"Using device: {self.device}")

        repo_dir = Path(__file__).resolve().parent.parent
        def resolve_path(p: Union[str, Path]) -> Path:
            p = Path(p)
            return p if p.is_absolute() else repo_dir / p

        test_dir = resolve_path(cfg.dataset.get("test_dir", "Offroad_Segmentation_testImages"))

        if self.checkpoint_path is not None:
            ckpt = resolve_path(self.checkpoint_path)
        else:
            ckpt = resolve_path(cfg.model.get("checkpoint_path", "segmentation_head.pth"))

        output_dir = resolve_path(cfg.output.get("output_dir", "predictions"))
        masks_dir = resolve_path(cfg.output.get("masks_dir", "predictions/masks"))
        masks_color_dir = resolve_path(cfg.output.get("masks_color_dir", "predictions/masks_color"))
        overlay_dir = resolve_path(cfg.output.get("overlay_dir", "predictions/overlay"))

        masks_dir.mkdir(parents=True, exist_ok=True)
        masks_color_dir.mkdir(parents=True, exist_ok=True)
        overlay_dir.mkdir(parents=True, exist_ok=True)

        img_transform, mask_transform = get_transforms(cfg, is_train=False)

        test_dataset = MaskDataset(
            test_dir, transform=img_transform, mask_transform=mask_transform, return_id=True
        )
        print(f"Test Dataset size: {len(test_dataset)}")

        if len(test_dataset) == 0:
            print(f"[Evaluator Warning] No test images found in '{test_dir}'.")
            return {"error": "Dataset empty"}

        test_loader = DataLoader(
            test_dataset, batch_size=cfg.training.get("batch_size", 2), shuffle=False
        )

        model, backbone = build_model(cfg)
        model = model.to(self.device)
        if backbone is not None:
            backbone = backbone.to(self.device)

        if ckpt.exists():
            print(f"Loading model checkpoint from '{ckpt}'...")
            state_dict = torch.load(ckpt, map_location=self.device)
            model.load_state_dict(state_dict)
            print("Model weights loaded successfully.")
        else:
            print(f"[Evaluator Warning] Checkpoint '{ckpt}' not found. Using uninitialized model.")

        model.eval()
        if backbone is not None:
            backbone.eval()

        ious = []
        accs = []
        dices = []
        all_class_ious = []

        mean_norm = np.array([0.485, 0.456, 0.406])
        std_norm = np.array([0.229, 0.224, 0.225])

        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Evaluating")
            for imgs, masks, names in pbar:
                imgs = imgs.to(self.device)
                masks = masks.to(self.device)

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

                masks_gt = masks.squeeze(1).long()

                iou, class_iou = compute_iou(outputs, masks_gt, num_classes=CANONICAL_NUM_CLASSES, return_per_class=True)
                acc = compute_pixel_accuracy(outputs, masks_gt)
                dice, _ = compute_dice(outputs, masks_gt, num_classes=CANONICAL_NUM_CLASSES, return_per_class=True)

                ious.append(iou)
                accs.append(acc)
                dices.append(dice)
                all_class_ious.append(class_iou)

                preds = torch.argmax(outputs, dim=1)

                for i in range(imgs.shape[0]):
                    name = names[i]
                    base = Path(name).stem

                    pred_mask = preds[i].cpu().numpy().astype(np.uint8)

                    # 1. Save raw prediction mask (0..10)
                    Image.fromarray(pred_mask).save(masks_dir / f"{base}.png")

                    # 2. Save colored segmentation map (RGB -> BGR for cv2)
                    color_mask_rgb = mask_to_color(pred_mask)
                    save_image_rgb(masks_color_dir / f"{base}.png", color_mask_rgb)

                    # 3. Denormalize camera image tensor to RGB uint8
                    img_np = imgs[i].cpu().numpy()
                    img_np = np.moveaxis(img_np, 0, -1)
                    img_np = img_np * std_norm + mean_norm
                    img_np = np.clip(img_np, 0, 1)
                    camera_rgb = (img_np * 255).astype(np.uint8)

                    # 4. Generate perception overlay & dashboard
                    overlay_rgb = cv2.addWeighted(camera_rgb, 0.45, color_mask_rgb, 0.65, 0)
                    overlay_rgb = draw_labels(overlay_rgb, pred_mask)

                    dashboard_rgb = build_dashboard(camera_rgb, color_mask_rgb, overlay_rgb)
                    save_image_rgb(overlay_dir / f"{base}.png", dashboard_rgb)

        mean_iou = float(np.nanmean(ious)) if ious else 0.0
        mean_acc = float(np.mean(accs)) if accs else 0.0
        mean_dice = float(np.mean(dices)) if dices else 0.0
        avg_class_ious = np.nanmean(all_class_ious, axis=0).tolist() if all_class_ious else []

        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        print(f"Mean IoU:           {mean_iou:.4f}")
        print(f"Mean Accuracy:      {mean_acc:.4f}")
        print(f"Mean Dice Score:    {mean_dice:.4f}")
        print("=" * 50)

        # Save metrics summary text file
        metrics_file = output_dir / "evaluation_metrics.txt"
        with open(metrics_file, "w") as f:
            f.write("EVALUATION SUMMARY REPORT\n")
            f.write("=" * 50 + "\n")
            f.write(f"Mean IoU:      {mean_iou:.4f}\n")
            f.write(f"Mean Accuracy: {mean_acc:.4f}\n")
            f.write(f"Mean Dice:     {mean_dice:.4f}\n")
            f.write("=" * 50 + "\n\n")
            f.write("Per-Class IoU:\n")
            f.write("-" * 40 + "\n")
            for cls_idx, cls_name in enumerate(CANONICAL_CLASS_NAMES):
                cls_iou = avg_class_ious[cls_idx] if cls_idx < len(avg_class_ious) else float("nan")
                f.write(f"  [{cls_idx:02d}] {cls_name:<18}: {cls_iou:.4f}\n")

        print(f"\nOutputs and metrics report saved to '{output_dir}/'")

        return {
            "mean_iou": mean_iou,
            "mean_accuracy": mean_acc,
            "mean_dice": mean_dice,
            "per_class_iou": avg_class_ious
        }


def evaluate_model(
    config_or_path: Optional[Union[Config, str, Path, Dict[str, Any]]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """Utility entry point for running model evaluation."""
    evaluator = Evaluator(config_or_path, checkpoint_path=checkpoint_path)
    return evaluator.evaluate()
