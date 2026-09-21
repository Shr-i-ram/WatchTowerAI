"""
Object Detection Visualization (Stage 4)

Draws YOLOE object bounding boxes, labels, and the OBJECT SUSPICIOUS ALERT
overlay on the webcam frame. Designed to coexist with the existing Stage 1/2/3
overlays without overwriting them.
"""

from typing import List, Set

import cv2
import numpy as np

from src.object_detection.detector import DetectedObject


def draw_object_detections(
    frame: np.ndarray,
    detections: List[DetectedObject],
) -> np.ndarray:
    """
    Draw bounding boxes and labels for all detected objects.

    Non-suspicious objects get a neutral color.
    Suspicious objects get an orange/yellow highlight.

    Args:
        frame: BGR image (will NOT be modified in-place; returns a copy).
        detections: List of DetectedObject from the detector.

    Returns:
        Annotated frame.
    """
    overlay = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox.astype(int)

        if det.is_suspicious:
            box_color = (0, 140, 255)  # Orange for suspicious
            text_color = (0, 200, 255)
            prefix = "⚠ "
        else:
            box_color = (180, 180, 180)  # Light gray for normal
            text_color = (200, 200, 200)
            prefix = ""

        # Draw bounding box (thin, so it doesn't overpower person boxes)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, 1)

        # Label text
        label_text = f"{prefix}{det.label} {det.confidence * 100:.0f}%"
        font_scale = 0.45
        font_thickness = 1
        (tw, th), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )

        # Position label above box (or inside if no room above)
        label_y1 = max(0, y1 - th - baseline - 4)
        label_y2 = label_y1 + th + baseline + 4

        cv2.rectangle(overlay, (x1, label_y1), (x1 + tw + 4, label_y2), (0, 0, 0), -1)
        cv2.putText(
            overlay, label_text,
            (x1 + 2, label_y2 - baseline - 1),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, font_thickness,
            cv2.LINE_AA,
        )

    return overlay


def draw_object_alert(
    frame: np.ndarray,
    confirmed_suspicious: Set[str],
) -> np.ndarray:
    """
    Draw the OBJECT SUSPICIOUS ALERT overlay in the top-right area of the frame.

    Only shown when at least one suspicious object has been temporally confirmed.

    Args:
        frame: BGR image.
        confirmed_suspicious: Set of confirmed suspicious object labels.

    Returns:
        Annotated frame.
    """
    if not confirmed_suspicious:
        return frame

    overlay = frame.copy()
    h, w = overlay.shape[:2]

    # ── Alert panel (top-right) ────────────────────────────────────────────
    # Sort labels for consistent display
    sorted_labels = sorted(confirmed_suspicious)
    detected_text = ", ".join(sorted_labels)

    title = "OBJECT SUSPICIOUS ALERT"
    detail = f"Detected: {detected_text}"

    font_scale_title = 0.6
    font_scale_detail = 0.5
    font_thickness = 2

    (tw_title, th_title), _ = cv2.getTextSize(
        title, cv2.FONT_HERSHEY_SIMPLEX, font_scale_title, font_thickness
    )
    (tw_detail, th_detail), _ = cv2.getTextSize(
        detail, cv2.FONT_HERSHEY_SIMPLEX, font_scale_detail, 1
    )

    panel_w = max(tw_title, tw_detail) + 20
    panel_h = th_title + th_detail + 30
    panel_x = w - panel_w - 10
    panel_y = 10

    # Red background for alert
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (0, 0, 180),  # Dark red
        -1,
    )
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (0, 0, 255),  # Bright red border
        2,
    )

    # Title text
    cv2.putText(
        overlay, title,
        (panel_x + 10, panel_y + th_title + 8),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale_title,
        (255, 255, 255), font_thickness, cv2.LINE_AA,
    )

    # Detail text
    cv2.putText(
        overlay, detail,
        (panel_x + 10, panel_y + th_title + th_detail + 20),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale_detail,
        (255, 220, 220), 1, cv2.LINE_AA,
    )

    return overlay
