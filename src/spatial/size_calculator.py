"""
Physical size estimation from depth maps and camera intrinsics.

Converts pixel dimensions of detected entities into approximate real-world
dimensions using the pinhole camera model.
"""

import numpy as np
from typing import Optional, Tuple


class SpatialCalculator:
    """Estimates distance and physical size of detected entities using depth maps."""

    def __init__(self):
        pass

    def estimate_size(
        self,
        bbox: Tuple[int, int, int, int],
        depth: float,
        intrinsics: np.ndarray,
    ) -> Optional[Tuple[float, float]]:
        """
        Estimate the visible physical size (width, height) in metres.

        Uses pinhole camera model:
            Real Width  = Pixel Width  * Depth / Focal Length X
            Real Height = Pixel Height * Depth / Focal Length Y

        Args:
            bbox: (x1, y1, x2, y2) pixel bounding box.
            depth: Estimated distance in metres.
            intrinsics: (3, 3) camera intrinsic matrix.

        Returns:
            (width_m, height_m) or None if intrinsics invalid.
        """
        if depth is None or depth <= 0:
            return None

        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]

        if fx <= 0 or fy <= 0 or not np.isfinite(fx) or not np.isfinite(fy):
            return None

        x1, y1, x2, y2 = bbox
        pixel_width = x2 - x1
        pixel_height = y2 - y1

        if pixel_width <= 0 or pixel_height <= 0:
            return None

        real_width = pixel_width * depth / fx
        real_height = pixel_height * depth / fy

        return (round(real_width, 2), round(real_height, 2))
