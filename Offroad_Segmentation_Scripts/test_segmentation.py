"""
Segmentation Validation / Test Script
Evaluates a trained segmentation head and saves prediction masks/visualizations.
Refactored to use the offroad_terrain_perception package library.
"""

import os
import argparse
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
    compute_dice,
)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    parser = argparse.ArgumentParser(description='Segmentation prediction/inference script')
    parser.add_argument('--model_path', type=str, default=os.path.join(script_dir, '..', 'segmentation_head.pth'))
    parser.add_argument('--data_dir', type=str, default=os.path.join(script_dir, '..', 'Offroad_Segmentation_testImages'))
    parser.add_argument('--output_dir', type=str, default='./predictions')
    parser.add_argument('--batch_size', type=int, default=2)
    args, _ = parser.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    w = int(((960 / 2) // 14) * 14)
    h = int(((540 / 2) // 14) * 14)

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
    ])

    if not os.path.exists(args.data_dir):
        print(f"Data directory '{args.data_dir}' not found.")
        return

    valset = MaskDataset(data_dir=args.data_dir, transform=transform, mask_transform=mask_transform)
    val_loader = DataLoader(valset, batch_size=args.batch_size, shuffle=False)

    print("Loading DINOv2 backbone...")
    backbone_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    backbone_model.eval()
    backbone_model.to(device)

    dummy = torch.randn(1, 3, h, w).to(device)
    with torch.no_grad():
        output = backbone_model.forward_features(dummy)["x_norm_patchtokens"]
    n_embedding = output.shape[2]

    classifier = SegmentationHeadConvNeXt(
        in_channels=n_embedding,
        out_channels=n_classes,
        tokenW=w // 14,
        tokenH=h // 14
    ).to(device)

    if os.path.exists(args.model_path):
        classifier.load_state_dict(torch.load(args.model_path, map_location=device))
        print("Model loaded successfully!")
    else:
        print(f"Warning: model weights path '{args.model_path}' not found.")

    classifier.eval()

    masks_dir = os.path.join(args.output_dir, 'masks')
    masks_color_dir = os.path.join(args.output_dir, 'masks_color')
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(masks_color_dir, exist_ok=True)

    iou_scores = []
    pixel_accuracies = []

    with torch.no_grad():
        pbar = tqdm(val_loader) if len(valset) > 0 else []
        for imgs, labels, data_ids in pbar:
            imgs, labels = imgs.to(device), labels.to(device)

            output = backbone_model.forward_features(imgs)["x_norm_patchtokens"]
            logits = classifier(output)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)

            labels_squeezed = labels.squeeze(dim=1).long()
            predicted_masks = torch.argmax(outputs, dim=1)

            iou, _ = compute_iou(outputs, labels_squeezed)
            pixel_acc = compute_pixel_accuracy(outputs, labels_squeezed)

            iou_scores.append(iou)
            pixel_accuracies.append(pixel_acc)

            for i in range(imgs.shape[0]):
                data_id = data_ids[i]
                base_name = os.path.splitext(data_id)[0]

                pred_mask = predicted_masks[i].cpu().numpy().astype(np.uint8)
                Image.fromarray(pred_mask).save(os.path.join(masks_dir, f'{base_name}_pred.png'))

                pred_color = mask_to_color(pred_mask)
                cv2.imwrite(os.path.join(masks_color_dir, f'{base_name}_pred_color.png'),
                            cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR))

    if len(iou_scores) > 0:
        print("\nEvaluation Results")
        print(f"Mean IoU: {np.nanmean(iou_scores):.4f}")
        print(f"Mean Accuracy: {np.mean(pixel_accuracies):.4f}")


if __name__ == "__main__":
    main()
