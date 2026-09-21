"""
Visualization helpers for spatial estimation overlay.

Draws estimated distance and size info near person and object bounding boxes.
"""

import cv2
import numpy as np
from typing import Optional, Tuple


# Colors
_COLOR_DISTANCE = (180, 200, 255)  # Light blue
_COLOR_SIZE = (180, 220, 180)  # Light green


def draw_spatial_info(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    distance: Optional[float] = None,
    size: Optional[Tuple[float, float]] = None,
    below_box: bool = True,
) -> np.ndarray:
    """
    Draw distance and size info near a bounding box.

    Args:
        frame: BGR image (modified in place).
        bbox: (x1, y1, x2, y2) bounding box.
        distance: Estimated distance in metres, or None.
        size: (width_m, height_m) estimated size, or None.
        below_box: If True, draw info below the box; otherwise above.

    Returns:
        The modified frame.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]

    lines = []
    if distance is not None:
        lines.append(f"Distance: ~{distance:.1f} m")
    if size is not None:
        w_m, h_m = size
        lines.append(f"Size: ~{w_m:.2f}m x {h_m:.2f}m")

    if not lines:
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.42
    thickness = 1
    line_height = 16

    # Position
    if below_box:
        start_y = y2 + 14
    else:
        start_y = y1 - line_height * len(lines) - 4

    # Background rectangle
    max_text_width = 0
    for line in lines:
        (tw, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_text_width = max(max_text_width, tw)

    pad = 3
    bg_x1 = max(x1, 0)
    bg_y1 = max(start_y - line_height + pad, 0)
    bg_x2 = min(bg_x1 + max_text_width + pad * 2, frame.shape[1])
    bg_y2 = min(start_y + pad, frame.shape[0])

    overlay = frame.copy()
    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Draw text
    for i, line in enumerate(lines):
        color = _COLOR_DISTANCE if i == 0 else _COLOR_SIZE
        ty = start_y + i * line_height
        if 0 < ty < frame.shape[0]:
            cv2.putText(frame, line, (bg_x1 + pad, ty), font, font_scale, color, thickness, cv2.LINE_AA)

    return frame
