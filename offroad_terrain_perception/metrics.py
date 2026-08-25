import torch
import numpy as np
from offroad_terrain_perception.constants import N_CLASSES

def compute_iou(pred, target, num_classes=N_CLASSES):
    """
    Compute mean Intersection-over-Union (mIoU) and per-class IoUs.
    
    Args:
        pred (torch.Tensor or np.ndarray): Logits or predicted class indices.
        target (torch.Tensor or np.ndarray): Ground truth class indices.
        num_classes (int): Number of terrain classes.
        
    Returns:
        tuple: (mean_iou, list_of_class_ious)
    """
    if isinstance(pred, torch.Tensor):
        if pred.dim() > 3:
            pred = torch.argmax(pred, dim=1)
        pred = pred.view(-1).cpu().numpy()
    elif isinstance(pred, np.ndarray) and pred.ndim > 2:
        pred = np.argmax(pred, axis=0 if pred.ndim == 3 else 1).reshape(-1)
    else:
        pred = np.asarray(pred).reshape(-1)

    if isinstance(target, torch.Tensor):
        target = target.view(-1).cpu().numpy()
    else:
        target = np.asarray(target).reshape(-1)

    ious = []
    for c in range(num_classes):
        p = (pred == c)
        t = (target == c)

        intersection = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()

        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append(float(intersection / union))

    return float(np.nanmean(ious)), ious


def compute_pixel_accuracy(pred, target):
    """
    Compute pixel-level classification accuracy.
    
    Args:
        pred (torch.Tensor or np.ndarray): Logits or predicted class indices.
        target (torch.Tensor or np.ndarray): Ground truth class indices.
        
    Returns:
        float: Accuracy score in [0.0, 1.0].
    """
    if isinstance(pred, torch.Tensor):
        if pred.dim() > 3:
            pred = torch.argmax(pred, dim=1)
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()

    return float(np.mean(pred == target))


def compute_dice(pred, target, num_classes=N_CLASSES, smooth=1e-6):
    """
    Compute mean Dice coefficient (F1 score) and per-class Dice scores.
    """
    if isinstance(pred, torch.Tensor):
        if pred.dim() > 3:
            pred = torch.argmax(pred, dim=1)
        pred = pred.view(-1).cpu().numpy()
    else:
        pred = np.asarray(pred).reshape(-1)

    if isinstance(target, torch.Tensor):
        target = target.view(-1).cpu().numpy()
    else:
        target = np.asarray(target).reshape(-1)

    dices = []
    for c in range(num_classes):
        p = (pred == c)
        t = (target == c)

        intersection = np.logical_and(p, t).sum()
        total = p.sum() + t.sum()

        dice = (2.0 * intersection + smooth) / (total + smooth)
        dices.append(float(dice))

    return float(np.mean(dices)), dices
