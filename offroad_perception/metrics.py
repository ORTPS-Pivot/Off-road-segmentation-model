"""
Evaluation metrics for semantic segmentation.
Computes Mean IoU, Per-Class IoU, Pixel Accuracy, and Dice Score.
"""

import torch
import numpy as np
from typing import Tuple, List, Union, Optional
from .taxonomy import CANONICAL_NUM_CLASSES


def compute_iou(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = CANONICAL_NUM_CLASSES,
    ignore_index: int = 255,
    return_per_class: bool = True
) -> Union[float, Tuple[float, List[float]]]:
    """
    Compute Intersection over Union (IoU) per class and mean IoU.

    Args:
        pred: Predicted logits (B, C, H, W) or predicted class indices (B, H, W) or (N,).
        target: Target ground truth class indices (B, H, W) or (N,).
        num_classes: Total number of classes (default: 11).
        ignore_index: Class index to ignore.
        return_per_class: If True, returns (mean_iou, class_ious_list). If False, returns mean_iou.

    Returns:
        Mean IoU score, or tuple of (mean_iou, list_of_class_ious).
    """
    if pred.ndim == 4:
        pred = torch.argmax(pred, dim=1)

    pred = pred.view(-1)
    target = target.view(-1)

    ious = []
    for c in range(num_classes):
        if c == ignore_index:
            continue

        p = (pred == c)
        t = (target == c)

        intersection = (p & t).sum().float()
        union = (p | t).sum().float()

        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append((intersection / union).cpu().numpy().item())

    mean_iou = float(np.nanmean(ious)) if not np.all(np.isnan(ious)) else 0.0

    if return_per_class:
        return mean_iou, ious
    return mean_iou


def compute_pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute overall pixel accuracy.

    Args:
        pred: Predicted logits (B, C, H, W) or predicted class indices.
        target: Ground truth class indices.

    Returns:
        Float pixel accuracy in range [0, 1].
    """
    if pred.ndim == 4:
        pred = torch.argmax(pred, dim=1)

    acc = (pred == target).float().mean().cpu().numpy().item()
    return float(acc)


def compute_dice(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = CANONICAL_NUM_CLASSES,
    smooth: float = 1e-6,
    return_per_class: bool = True
) -> Union[float, Tuple[float, List[float]]]:
    """
    Compute Dice coefficient (F1 score) per class and mean Dice score.

    Args:
        pred: Predicted logits or predicted class indices.
        target: Ground truth class indices.
        num_classes: Total number of classes (default: 11).
        smooth: Smoothing factor to avoid division by zero.
        return_per_class: If True, returns (mean_dice, class_dices_list).

    Returns:
        Mean Dice score, or tuple of (mean_dice, list_of_class_dices).
    """
    if pred.ndim == 4:
        pred = torch.argmax(pred, dim=1)

    pred = pred.view(-1)
    target = target.view(-1)

    dices = []
    for c in range(num_classes):
        p = (pred == c)
        t = (target == c)

        intersection = (p & t).sum().float()
        dice = (2.0 * intersection + smooth) / (p.sum().float() + t.sum().float() + smooth)
        dices.append(dice.cpu().numpy().item())

    mean_dice = float(np.nanmean(dices)) if not np.all(np.isnan(dices)) else 0.0

    if return_per_class:
        return mean_dice, dices
    return mean_dice


def evaluate_metrics(
    model: torch.nn.Module,
    backbone: Optional[torch.nn.Module],
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int = CANONICAL_NUM_CLASSES
) -> Tuple[float, float, float]:
    """
    Evaluate Mean IoU, Mean Dice, and Pixel Accuracy across a DataLoader.

    Args:
        model: Segmentation head model.
        backbone: Feature extractor backbone (optional).
        data_loader: PyTorch DataLoader.
        device: torch device.
        num_classes: Total number of classes.

    Returns:
        Tuple of (mean_iou, mean_dice, mean_pixel_accuracy).
    """
    model.eval()
    if backbone is not None:
        backbone.eval()

    iou_scores = []
    dice_scores = []
    acc_scores = []

    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 3:
                imgs, labels, _ = batch
            else:
                imgs, labels = batch

            imgs = imgs.to(device)
            labels = labels.to(device).squeeze(1).long()

            if backbone is not None:
                tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]
                logits = model(tokens)
            else:
                logits = model(imgs)
                if isinstance(logits, dict):
                    logits = logits.get("out", logits)

            if logits.shape[2:] != imgs.shape[2:]:
                logits = torch.nn.functional.interpolate(
                    logits, size=imgs.shape[2:], mode="bilinear", align_corners=False
                )

            iou, _ = compute_iou(logits, labels, num_classes=num_classes, return_per_class=True)
            dice, _ = compute_dice(logits, labels, num_classes=num_classes, return_per_class=True)
            acc = compute_pixel_accuracy(logits, labels)

            iou_scores.append(iou)
            dice_scores.append(dice)
            acc_scores.append(acc)

    return float(np.nanmean(iou_scores)), float(np.nanmean(dice_scores)), float(np.nanmean(acc_scores))
