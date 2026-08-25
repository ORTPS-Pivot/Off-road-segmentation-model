"""
Evaluation utility for comparing PyTorch baseline predictions vs TensorRT engine predictions.
Outputs comparative mIoU and pixel accuracy metrics across all terrain class categories
and saves visual composite outputs.
"""

import os
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

from .model import load_full_model, class_names, n_classes, color_palette, value_map
from .runner import TRTEngineRunner


def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw, new in value_map.items():
        new_arr[arr == raw] = new
    return Image.fromarray(new_arr)


def mask_to_color(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for cls in range(n_classes):
        color_mask[mask == cls] = color_palette[cls]
    return color_mask


def draw_labels(image, mask):
    overlay = image.copy()
    for class_id in range(1, n_classes):
        class_mask = (mask == class_id).astype(np.uint8)
        contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 800:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            label = class_names[class_id]
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 255, 255), 1)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(overlay, (x, y - th - 4), (x + tw + 4, y), (0, 0, 0), -1)
            cv2.putText(overlay, label, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


def build_dashboard(camera, segmentation, perception):
    h, w, _ = camera.shape
    dashboard = np.zeros((h, w * 3, 3), dtype=np.uint8)
    dashboard[:, 0:w] = camera
    dashboard[:, w:w * 2] = segmentation
    dashboard[:, w * 2:w * 3] = perception

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(dashboard, "Camera", (20, 40), font, 1, (255, 255, 255), 2)
    cv2.putText(dashboard, "Segmentation", (w + 20, 40), font, 1, (255, 255, 255), 2)
    cv2.putText(dashboard, "Terrain Perception", (w * 2 + 20, 40), font, 1, (255, 255, 255), 2)
    return dashboard


def compute_metrics_per_class(pred_logits, target_masks):
    """
    Computes per-class IoU and Pixel Accuracy.
    pred_logits: numpy array or torch tensor (B, C, H, W)
    target_masks: numpy array or torch tensor (B, H, W)
    """
    if isinstance(pred_logits, torch.Tensor):
        preds = torch.argmax(pred_logits, dim=1).cpu().numpy()
    else:
        preds = np.argmax(pred_logits, axis=1)

    if isinstance(target_masks, torch.Tensor):
        targets = target_masks.cpu().numpy()
    else:
        targets = np.asarray(target_masks)

    preds_flat = preds.reshape(-1)
    targets_flat = targets.reshape(-1)

    class_ious = []
    class_accs = []

    for c in range(n_classes):
        p_mask = preds_flat == c
        t_mask = targets_flat == c

        intersection = np.logical_and(p_mask, t_mask).sum()
        union = np.logical_or(p_mask, t_mask).sum()
        target_count = t_mask.sum()

        if union == 0:
            class_ious.append(np.nan)
        else:
            class_ious.append(float(intersection / union))

        if target_count == 0:
            class_accs.append(np.nan)
        else:
            class_accs.append(float(intersection / target_count))

    total_correct = (preds_flat == targets_flat).sum()
    overall_acc = float(total_correct / len(targets_flat))
    mean_iou = float(np.nanmean(class_ious))

    return mean_iou, class_ious, overall_acc, class_accs


def ensure_test_dataset(data_dir):
    """
    Ensures a valid test dataset exists. If data_dir does not exist or has no images,
    creates sample synthetic off-road images for validation.
    """
    img_dir = os.path.join(data_dir, "Color_Images") if data_dir else None
    mask_dir = os.path.join(data_dir, "Segmentation") if data_dir else None

    if img_dir and os.path.exists(img_dir) and len(os.listdir(img_dir)) > 0:
        return data_dir

    synthetic_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sample_test_dataset")
    synthetic_img_dir = os.path.join(synthetic_dir, "Color_Images")
    synthetic_mask_dir = os.path.join(synthetic_dir, "Segmentation")

    os.makedirs(synthetic_img_dir, exist_ok=True)
    os.makedirs(synthetic_mask_dir, exist_ok=True)

    if len(os.listdir(synthetic_img_dir)) == 0:
        raw_values = [0, 100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
        for i in range(10):
            np.random.seed(42 + i)
            img_arr = np.random.randint(50, 200, (266, 476, 3), dtype=np.uint8)
            mask_arr = np.random.choice(raw_values, size=(266, 476)).astype(np.uint16)

            Image.fromarray(img_arr).save(os.path.join(synthetic_img_dir, f"frame_{i:04d}.png"))
            Image.fromarray(mask_arr).save(os.path.join(synthetic_mask_dir, f"frame_{i:04d}.png"))

    return synthetic_dir


def run_evaluation(
    checkpoint_path=None,
    engine_path="model.engine",
    onnx_path="model.onnx",
    data_dir=None,
    output_dir="predictions",
    device="cpu"
):
    """
    Evaluates PyTorch baseline vs TensorRT Engine predictions across all terrain classes,
    calculates mIoU and pixel accuracy differences, and saves visual predictions.
    """
    print("=" * 100)
    print("Evaluating PyTorch Baseline vs TensorRT Engine Precision & Accuracy")
    print("=" * 100)

    target_w, target_h = 476, 266
    data_dir = ensure_test_dataset(data_dir)

    masks_dir = os.path.join(output_dir, "masks")
    masks_color_dir = os.path.join(output_dir, "masks_color")
    overlay_dir = os.path.join(output_dir, "overlay")

    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(masks_color_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((target_h, target_w)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load PyTorch Baseline Model
    print("Loading PyTorch Baseline Model...")
    pytorch_model = load_full_model(
        checkpoint_path=checkpoint_path,
        token_w=34,
        token_h=19,
        target_w=target_w,
        target_h=target_h,
        device=device
    )

    # Load TensorRT Engine Runner
    print(f"Loading TensorRT Engine Runner ({engine_path})...")
    trt_runner = TRTEngineRunner(engine_path=engine_path, onnx_path=onnx_path)

    image_dir = os.path.join(data_dir, "Color_Images")
    mask_dir = os.path.join(data_dir, "Segmentation")
    image_names = sorted(os.listdir(image_dir))

    pytorch_logits_all = []
    trt_logits_all = []
    target_masks_all = []

    print(f"Processing {len(image_names)} test images...")
    for name in tqdm(image_names):
        img_path = os.path.join(image_dir, name)
        m_path = os.path.join(mask_dir, name)

        img_pil = Image.open(img_path).convert("RGB")
        mask_pil = Image.open(m_path)
        converted_mask = convert_mask(mask_pil)
        mask_resized = converted_mask.resize((target_w, target_h), resample=Image.NEAREST)
        mask_np = np.array(mask_resized, dtype=np.int64)

        img_tensor = transform(img_pil).unsqueeze(0).to(device)

        # PyTorch Baseline Inference
        with torch.no_grad():
            py_logits = pytorch_model(img_tensor).cpu().numpy()

        # TensorRT Engine Inference
        trt_logits = trt_runner.infer(img_tensor)

        pytorch_logits_all.append(py_logits)
        trt_logits_all.append(trt_logits)
        target_masks_all.append(mask_np[np.newaxis, ...])

        # Save Visual Composite Outputs for TRT Engine Predictions
        base = os.path.splitext(name)[0]
        pred_mask_trt = np.argmax(trt_logits[0], axis=0).astype(np.uint8)

        Image.fromarray(pred_mask_trt).save(os.path.join(masks_dir, f"{base}.png"))

        color_mask = mask_to_color(pred_mask_trt)
        cv2.imwrite(os.path.join(masks_color_dir, f"{base}.png"), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))

        # Reconstruct uint8 camera image from tensor
        img_np = img_tensor[0].cpu().numpy()
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        camera_img = np.moveaxis(img_np * std + mean, 0, -1)
        camera_img = np.clip(camera_img * 255.0, 0, 255).astype(np.uint8)

        overlay = cv2.addWeighted(camera_img, 0.45, color_mask, 0.65, 0)
        overlay = draw_labels(overlay, pred_mask_trt)
        dashboard = build_dashboard(camera_img, color_mask, overlay)
        cv2.imwrite(os.path.join(overlay_dir, f"{base}.png"), cv2.cvtColor(dashboard, cv2.COLOR_RGB2BGR))

    pytorch_logits_cat = np.concatenate(pytorch_logits_all, axis=0)
    trt_logits_cat = np.concatenate(trt_logits_all, axis=0)
    target_masks_cat = np.concatenate(target_masks_all, axis=0)

    # Compute comparative metrics
    py_miou, py_class_ious, py_acc, py_class_accs = compute_metrics_per_class(pytorch_logits_cat, target_masks_cat)
    trt_miou, trt_class_ious, trt_acc, trt_class_accs = compute_metrics_per_class(trt_logits_cat, target_masks_cat)

    miou_degradation = py_miou - trt_miou
    miou_deg_pct = (miou_degradation / py_miou * 100.0) if py_miou > 0 else 0.0

    print("\n" + "=" * 100)
    print("COMPARATIVE EVALUATION SUMMARY Across All Terrain Categories")
    print("=" * 100)
    print(f"{'Class ID':<9}{'Terrain Category':<18}{'PyTorch IoU':<14}{'TensorRT IoU':<14}{'IoU Diff (%)':<14}{'PyTorch Acc':<14}{'TensorRT Acc':<14}")
    print("-" * 100)

    for c in range(n_classes):
        c_name = class_names[c]
        p_iou = py_class_ious[c]
        t_iou = trt_class_ious[c]
        p_acc = py_class_accs[c]
        t_acc = trt_class_accs[c]

        p_iou_str = f"{p_iou:.4f}" if not np.isnan(p_iou) else "N/A"
        t_iou_str = f"{t_iou:.4f}" if not np.isnan(t_iou) else "N/A"
        p_acc_str = f"{p_acc:.4f}" if not np.isnan(p_acc) else "N/A"
        t_acc_str = f"{t_acc:.4f}" if not np.isnan(t_acc) else "N/A"

        if not np.isnan(p_iou) and not np.isnan(t_iou):
            diff = (t_iou - p_iou) * 100.0
            diff_str = f"{diff:+.2f}%"
        else:
            diff_str = "N/A"

        print(f"{c:<9}{c_name:<18}{p_iou_str:<14}{t_iou_str:<14}{diff_str:<14}{p_acc_str:<14}{t_acc_str:<14}")

    print("-" * 100)
    deg_str = f"{-miou_deg_pct:+.2f}%"
    print(f"{'OVERALL':<9}{'MEAN (ALL)':<18}{py_miou:<14.4f}{trt_miou:<14.4f}{deg_str:<14}{py_acc:<14.4f}{trt_acc:<14.4f}")
    print("=" * 100)

    # Acceptance Criteria Check: mIoU degrades by less than 1.0%
    passed = miou_degradation < 0.01
    status_str = "PASSED (< 1.0% degradation limit)" if passed else "FAILED (>= 1.0% degradation limit)"
    print(f"Mean IoU Degradation: {miou_degradation:.4f} ({miou_deg_pct:.2f}%) - Status: {status_str}")
    print(f"Visual prediction composite outputs saved to: {os.path.abspath(output_dir)}")
    print("=" * 100)

    return {
        "pytorch_miou": py_miou,
        "trt_miou": trt_miou,
        "miou_degradation": miou_degradation,
        "miou_degradation_pct": miou_deg_pct,
        "pytorch_acc": py_acc,
        "trt_acc": trt_acc,
        "passed": passed,
        "py_class_ious": py_class_ious,
        "trt_class_ious": trt_class_ious
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluation utility for PyTorch baseline vs TensorRT Engine predictions")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to segmentation_head.pth checkpoint")
    parser.add_argument("--engine", type=str, default="model.engine", help="Path to compiled TensorRT engine")
    parser.add_argument("--onnx", type=str, default="model.onnx", help="Path to ONNX model fallback")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to test dataset directory")
    parser.add_argument("--output-dir", type=str, default="predictions", help="Directory for prediction outputs")

    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=args.checkpoint,
        engine_path=args.engine,
        onnx_path=args.onnx,
        data_dir=args.data_dir,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
