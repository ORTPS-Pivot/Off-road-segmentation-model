import numpy as np
import torch
from .taxonomy import N_CLASSES


def compute_iou(pred, target, num_classes=N_CLASSES, return_per_class=False):
    """
    Compute mean Intersection over Union (mIoU) across classes.
    pred: logits tensor of shape (B, num_classes, H, W)
    target: ground truth mask tensor of shape (B, H, W)
    """
    pred_cls = torch.argmax(pred, dim=1).view(-1)
    target_flat = target.view(-1)

    ious = []
    for c in range(num_classes):
        pred_inds = pred_cls == c
        target_inds = target_flat == c

        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()

        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append((intersection / union).cpu().numpy())

    mean_iou = np.nanmean(ious)
    if return_per_class:
        return mean_iou, ious
    return mean_iou


def compute_pixel_accuracy(pred, target):
    """
    Compute pixel-level accuracy.
    pred: logits tensor of shape (B, num_classes, H, W)
    target: ground truth mask tensor of shape (B, H, W)
    """
    pred_cls = torch.argmax(pred, dim=1)
    return (pred_cls == target).float().mean().cpu().numpy()
