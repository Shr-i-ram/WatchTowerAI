"""
Monitoring Overlay Module

Provides reusable rendering functions for tracked persons, bounding boxes,
and the monitoring HUD (action, status, FPS, track count).
"""

from typing import Dict, List, Optional
import cv2
import numpy as np


def render_tracked_persons(
    frame: np.ndarray,
    tracked_persons: list,
    track_id_to_identity: dict,
    track_id_to_sim: dict,
) -> np.ndarray:
    """
    Draw person bounding boxes with identity + track ID labels.

    Args:
        frame: BGR image.
        tracked_persons: List of TrackedPerson from the tracker.
        track_id_to_identity: Dict[track_id → identity string].
        track_id_to_sim: Dict[track_id → similarity float].

    Returns:
        Annotated frame.
    """
    overlay = frame.copy()

    for person in tracked_persons:
        x1, y1, x2, y2 = person.bbox.astype(int)
        tid = person.track_id

        # Get identity info
        identity = track_id_to_identity.get(tid, "UNKNOWN")
        sim = track_id_to_sim.get(tid, 0.0)

        # Colors
        if identity == "UNKNOWN":
            label_color = (0, 0, 255)    # Red
            box_color = (0, 0, 255)
        else:
            label_color = (0, 200, 0)    # Green
            box_color = (0, 200, 0)

        # Draw bounding box
        cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, 2)

        # Build label: "Shriram | 96.4%" + "Track #7"
        if identity == "UNKNOWN":
            id_text = f"UNKNOWN | {sim * 100:.1f}%"
        else:
            id_text = f"{identity} | {sim * 100:.1f}%"
        track_text = f"Track #{tid}"

        # Draw identity label background + text
        font_scale = 0.65
        font_thickness = 2
        (tw, th), baseline = cv2.getTextSize(
            id_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )

        label_x1 = x1
        label_y1 = y1 - 48 - baseline
        label_x2 = x1 + max(tw, 130) + 10
        label_y2 = y1 - baseline

        # Ensure label stays within frame
        if label_y1 < 0:
            label_y1 = y1 + baseline + 5
            label_y2 = y1 + baseline + 48 + 5

        # Background for identity
        cv2.rectangle(overlay, (label_x1, label_y1), (label_x2, label_y2), (0, 0, 0), -1)
        cv2.putText(
            overlay, id_text,
            (label_x1 + 5, label_y1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, label_color, font_thickness, cv2.LINE_AA,
        )

        # Background for track ID
        track_y1 = label_y2 + 2
        track_y2 = track_y1 + 22
        cv2.rectangle(overlay, (label_x1, track_y1), (label_x2, track_y2), (40, 40, 40), -1)
        cv2.putText(
            overlay, track_text,
            (label_x1 + 5, track_y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
        )

    return overlay


def draw_bottom_panel(
    frame: np.ndarray,
    action: str,
    confidence: float,
    action_status: str,
    object_status: str,
    fps: float,
    num_persons: int,
    num_active_sessions: int,
) -> np.ndarray:
    """
    Draw the combined Stage 2 + 3 + 4 information panel at the bottom.
    """
    overlay = frame.copy()
    h, w = overlay.shape[:2]

    # ── Action info panel (bottom-left) ────────────────────────────────────
    panel_h = 160
    panel_w = 420
    panel_x = 10
    panel_y = h - panel_h - 10

    # Semi-transparent background
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (255, 255, 255), 1)

    # Title
    cv2.putText(
        overlay, "SCENE ACTION", (panel_x + 10, panel_y + 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
    )

    # Action name
    cv2.putText(
        overlay, f"{action}", (panel_x + 10, panel_y + 48),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA,
    )

    # Confidence
    cv2.putText(
        overlay, f"Confidence: {confidence * 100:.1f}%", (panel_x + 10, panel_y + 72),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA,
    )

    # Action status
    action_status_color = (0, 0, 255) if action_status == "SUSPICIOUS" else (0, 200, 0)
    cv2.putText(
        overlay, f"ACTION STATUS: {action_status}", (panel_x + 10, panel_y + 96),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, action_status_color, 2, cv2.LINE_AA,
    )

    # Object status (Stage 4)
    obj_status_color = (0, 0, 255) if object_status == "SUSPICIOUS" else (0, 200, 0)
    cv2.putText(
        overlay, f"OBJECT STATUS: {object_status}", (panel_x + 10, panel_y + 118),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, obj_status_color, 2, cv2.LINE_AA,
    )

    # Active sessions
    cv2.putText(
        overlay, f"Active Tracks: {num_active_sessions}", (panel_x + 10, panel_y + 140),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
    )

    # ── FPS and person count (top-left) ────────────────────────────────────
    stats_text = f"FPS: {fps:.1f}  |  Persons: {num_persons}"
    (tw, th), _ = cv2.getTextSize(stats_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(overlay, (10, 10), (10 + tw + 10, 10 + th + 10), (0, 0, 0), -1)
    cv2.putText(
        overlay, stats_text, (15, 10 + th + 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
    )

    return overlay
