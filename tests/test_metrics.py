import torch
import numpy as np
from offroad_perception.metrics import compute_iou, compute_pixel_accuracy, compute_dice


def test_compute_metrics_perfect_prediction():
    # Synthetic target with class indices 0, 1, 2, 6, 10
    target = torch.tensor([[0, 1, 2], [6, 10, 0]], dtype=torch.long)
    # Logits where predicted class matches target
    logits = torch.zeros(1, 11, 2, 3)
    for r in range(2):
        for c in range(3):
            cls_idx = target[r, c].item()
            logits[0, cls_idx, r, c] = 10.0

    mean_iou, class_ious = compute_iou(logits, target, num_classes=11, return_per_class=True)
    pixel_acc = compute_pixel_accuracy(logits, target)
    mean_dice, class_dices = compute_dice(logits, target, num_classes=11, return_per_class=True)

    assert pixel_acc == 1.0
    assert mean_iou == 1.0
    assert mean_dice == 1.0
    assert len(class_ious) == 11
