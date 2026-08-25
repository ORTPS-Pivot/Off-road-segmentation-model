"""
Segmentation Test / Evaluation Script
Runs inference on dataset, evaluates metrics and saves predictions.
Refactored to use the offroad_terrain_perception package library.
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

from offroad_terrain_perception import (
    value_map,
    class_names,
    n_classes,
    color_palette,
    convert_mask,
    mask_to_color,
    draw_labels,
    build_dashboard,
    MaskDataset,
    SegmentationHeadConvNeXt,
    compute_iou,
    compute_pixel_accuracy,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    script_dir = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(script_dir, "segmentation_head.pth")
    data_dir = os.path.join(script_dir, "Offroad_Segmentation_testImages")
    output_dir = os.path.join(script_dir, "predictions")

    masks_dir = os.path.join(output_dir, "masks")
    masks_color_dir = os.path.join(output_dir, "masks_color")
    overlay_dir = os.path.join(output_dir, "overlay")

    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(masks_color_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    w = int(((960 / 2) // 14) * 14)
    h = int(((540 / 2) // 14) * 14)

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((h, w), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])

    dataset = MaskDataset(data_dir, transform, mask_transform)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    print("Dataset size:", len(dataset))

    print("Loading DINOv2")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    backbone.eval()
    backbone.to(device)

    dummy = torch.randn(1, 3, h, w).to(device)

    with torch.no_grad():
        tokens = backbone.forward_features(dummy)["x_norm_patchtokens"]

    embed_dim = tokens.shape[2]

    model = SegmentationHeadConvNeXt(embed_dim, n_classes, w // 14, h // 14).to(device)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded from:", model_path)
    else:
        print(f"Warning: Model path '{model_path}' not found. Running with unweighted model.")

    model.eval()

    ious = []
    accs = []

    with torch.no_grad():
        pbar = tqdm(loader) if len(dataset) > 0 else []

        for imgs, masks, names in pbar:
            imgs = imgs.to(device)
            masks = masks.to(device)

            tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]
            logits = model(tokens)

            logits = F.interpolate(
                logits,
                size=imgs.shape[2:],
                mode="bilinear",
                align_corners=False
            )

            masks_gt = masks.squeeze(1).long()

            iou, _ = compute_iou(logits, masks_gt)
            acc = compute_pixel_accuracy(logits, masks_gt)

            ious.append(iou)
            accs.append(acc)

            preds = torch.argmax(logits, 1)

            for i in range(imgs.shape[0]):
                name = names[i]
                base = os.path.splitext(name)[0]

                pred_mask = preds[i].cpu().numpy().astype(np.uint8)

                Image.fromarray(pred_mask).save(
                    os.path.join(masks_dir, f"{base}.png")
                )

                color_mask = mask_to_color(pred_mask)

                cv2.imwrite(
                    os.path.join(masks_color_dir, f"{base}.png"),
                    cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)
                )

                img = imgs[i].cpu().numpy()

                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])

                img = np.moveaxis(img, 0, -1)
                img = img * std + mean
                img = np.clip(img, 0, 1)
                img = (img * 255).astype(np.uint8)

                overlay = cv2.addWeighted(img, 0.45, color_mask, 0.65, 0)
                overlay = draw_labels(overlay, pred_mask)

                dashboard = build_dashboard(img, color_mask, overlay)

                cv2.imwrite(
                    os.path.join(overlay_dir, f"{base}.png"),
                    cv2.cvtColor(dashboard, cv2.COLOR_RGB2BGR)
                )

    if len(ious) > 0:
        print("\nEvaluation Results")
        print("Mean IoU:", np.nanmean(ious))
        print("Mean Accuracy:", np.mean(accs))
        print("\nOutputs saved in predictions/")


if __name__ == "__main__":
    main()
