import cv2
import numpy as np
from offroad_terrain_perception.constants import CLASS_NAMES, N_CLASSES

def extract_detections(mask, min_area=800, class_names=None, exclude_classes=None, score_map=None):
    """
    Extract 2D bounding box vision detections from segmentation mask contours.

    Args:
        mask (np.ndarray): HxW uint8 mask array with class IDs.
        min_area (int): Minimum contour area in pixels to generate a detection.
        class_names (list, optional): List of class name strings.
        exclude_classes (iterable, optional): Class IDs to ignore (e.g., {0} or {0, 10} for background/sky).
        score_map (np.ndarray, optional): Probability or confidence map for scoring detections.

    Returns:
        list of dict: List of detection dicts with keys:
            - 'class_id': int
            - 'class_name': str
            - 'bbox': tuple (x, y, w, h)
            - 'score': float confidence score
    """
    if class_names is None:
        class_names = CLASS_NAMES
    
    if exclude_classes is None:
        exclude_classes = {0} # Default exclude background
    else:
        exclude_classes = set(exclude_classes)

    num_classes = len(class_names)
    detections = []

    for class_id in range(num_classes):
        if class_id in exclude_classes:
            continue

        class_mask = (mask == class_id).astype(np.uint8)
        if not np.any(class_mask):
            continue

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
            class_name = class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}"

            score = 1.0
            if score_map is not None:
                if score_map.ndim == 3 and score_map.shape[0] > class_id:
                    crop_mask = class_mask[y:y+h, x:x+w]
                    crop_scores = score_map[class_id, y:y+h, x:x+w]
                    if crop_mask.sum() > 0:
                        score = float(crop_scores[crop_mask == 1].mean())

            detections.append({
                'class_id': int(class_id),
                'class_name': str(class_name),
                'bbox': (int(x), int(y), int(w), int(h)),
                'score': float(score)
            })

    return detections
