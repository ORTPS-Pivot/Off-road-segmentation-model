"""
Segmentation Training Script
Refactored to use offroad_terrain_perception library.
"""

import os
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from offroad_terrain_perception import (
    n_classes,
    MaskDataset,
    SegmentationHeadConvNeXt,
    compute_iou,
    compute_pixel_accuracy,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(script_dir, "..", "Offroad_Segmentation_Training_Dataset", "train")
    val_dir = os.path.join(script_dir, "..", "Offroad_Segmentation_Training_Dataset", "val")

    w = int(((960 / 2) // 14) * 14)
    h = int(((540 / 2) // 14) * 14)

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((h, w), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])

    trainset = MaskDataset(train_dir, transform, mask_transform)
    valset = MaskDataset(val_dir, transform, mask_transform)

    if len(trainset) == 0 or len(valset) == 0:
        print("Training or validation set not found.")
        return

    train_loader = DataLoader(trainset, batch_size=2, shuffle=True, num_workers=2)
    val_loader = DataLoader(valset, batch_size=2)

    print("Backbone loading...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    backbone.eval()
    backbone.to(device)

    imgs, _, _ = next(iter(train_loader))
    imgs = imgs.to(device)

    with torch.no_grad():
        tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]

    classifier = SegmentationHeadConvNeXt(tokens.shape[2], n_classes, w // 14, h // 14).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(10):
        classifier.train()
        train_losses = []
        for imgs, masks, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/10"):
            imgs, masks = imgs.to(device), masks.to(device).squeeze(1).long()
            optimizer.zero_grad()
            with torch.no_grad():
                tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]
            logits = classifier(tokens)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        print(f"Epoch {epoch + 1} Train Loss: {np.mean(train_losses):.4f}")

    model_path = os.path.join(script_dir, "..", "segmentation_head.pth")
    torch.save(classifier.state_dict(), model_path)
    print("Model saved to:", model_path)


if __name__ == "__main__":
    main()
