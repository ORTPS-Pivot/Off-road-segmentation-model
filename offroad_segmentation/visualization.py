import cv2
import numpy as np
from .taxonomy import CLASS_NAMES, N_CLASSES


def draw_labels(image, mask):
    """
    Draw bounding boxes and class labels on detected terrain contours.
    """
    overlay = image.copy()

    for class_id in range(1, N_CLASSES):
        class_mask = (mask == class_id).astype(np.uint8)

        contours, _ = cv2.findContours(
            class_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area < 800:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            label = CLASS_NAMES[class_id]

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
    Combine Camera feed, Segmentation map, and Perception view side-by-side into a rover dashboard.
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
