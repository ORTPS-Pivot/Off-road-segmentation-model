import cv2
import numpy as np
from offroad_terrain_perception.constants import CLASS_NAMES, N_CLASSES

def draw_labels(image, mask, class_names=None, num_classes=None, min_area=800):
    """
    Draw bounding box overlays and text labels for detected terrain regions on the image.
    
    Args:
        image (np.ndarray): HxWx3 BGR/RGB image array.
        mask (np.ndarray): HxW uint8 mask array containing class IDs.
        class_names (list, optional): Class names corresponding to class IDs.
        num_classes (int, optional): Number of total classes.
        min_area (int, optional): Minimum area threshold to draw bounding box.
        
    Returns:
        np.ndarray: Annotated image array.
    """
    if class_names is None:
        class_names = CLASS_NAMES
    if num_classes is None:
        num_classes = N_CLASSES

    overlay = image.copy()

    for class_id in range(1, num_classes):
        class_mask = (mask == class_id).astype(np.uint8)

        contours, _ = cv2.findContours(
            class_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            label = class_names[class_id] if class_id < len(class_names) else f"Class {class_id}"

            cv2.rectangle(
                overlay,
                (x, y),
                (x + w, y + h),
                (255, 255, 255),
                1
            )

            (tw, th), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                1
            )

            cv2.rectangle(
                overlay,
                (x, y - th - 4),
                (x + tw + 4, y),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                overlay,
                label,
                (x + 2, y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    return overlay


def build_dashboard(camera, segmentation, perception):
    """
    Combine original camera frame, color-coded segmentation mask, and terrain perception
    overlay side-by-side into a 3-panel perception dashboard image.
    
    Args:
        camera (np.ndarray): Original camera frame (HxWx3).
        segmentation (np.ndarray): Color-coded segmentation map (HxWx3).
        perception (np.ndarray): Terrain perception overlay (HxWx3).
        
    Returns:
        np.ndarray: Multi-panel dashboard image (Hx3Wx3).
    """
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
