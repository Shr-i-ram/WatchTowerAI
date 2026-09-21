"""
UniDepth V2 metric depth estimator.

Loads a pretrained UniDepth V2 model and runs inference on RGB frames
to produce metric depth maps and predicted camera intrinsics.
"""

import torch
import numpy as np
from typing import Optional


class UniDepthEstimator:
    """Wraps UniDepth V2 for monocular metric depth estimation."""

    def __init__(
        self,
        model_name: str = "lpiccinelli/unidepth-v2-vitl14",
        device: Optional[torch.device] = None,
    ):
        """
        Initialize UniDepth V2.

        Args:
            model_name: HuggingFace model identifier.
            device: torch device. Auto-detects CUDA if None.
        """
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the UniDepth V2 model from HuggingFace."""
        from unidepth.models import UniDepthV2

        print(f"[UniDepth] Loading model: {self.model_name}")
        self.model = UniDepthV2.from_pretrained(self.model_name)
        self.model = self.model.to(self.device).eval()
        print(f"[UniDepth] Model loaded on {self.device}")

    @torch.no_grad()
    def predict(self, frame_rgb: np.ndarray) -> dict:
        """
        Run depth estimation on a single RGB frame.

        Args:
            frame_rgb: (H, W, 3) uint8 RGB image (numpy).

        Returns:
            dict with:
                - "depth": (H, W) numpy float32 depth in metres
                - "intrinsics": (3, 3) numpy float64 predicted camera intrinsics
                - "confidence": (H, W) numpy float32 confidence map
        """
        # Convert numpy HWC -> torch CHW
        rgb_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1)  # (3, H, W)

        # Run UniDepth inference (no camera prior — let the model predict intrinsics)
        predictions = self.model.infer(rgb_tensor, camera=None)

        # Extract outputs
        depth = predictions["depth"].squeeze().cpu().numpy()  # (H, W)
        intrinsics = predictions["intrinsics"].squeeze().cpu().numpy()  # (3, 3)
        confidence = predictions["confidence"].squeeze().cpu().numpy()  # (H, W)

        return {
            "depth": depth,
            "intrinsics": intrinsics,
            "confidence": confidence,
        }

    def get_distance_in_region(
        self,
        depth_map: np.ndarray,
        bbox: tuple,
        mask: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        """
        Get robust distance estimate for a region in the depth map.

        Uses median depth of valid pixels. Prefers segmentation mask if provided.

        Args:
            depth_map: (H, W) metric depth in metres.
            bbox: (x1, y1, x2, y2) bounding box.
            mask: Optional (H, W) boolean segmentation mask. If provided, uses
                  mask pixels instead of full bbox.

        Returns:
            Median distance in metres, or None if no valid pixels.
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = depth_map.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        if mask is not None and mask.shape == depth_map.shape:
            # Use mask pixels within the bbox region
            region_mask = mask[y1:y2, x1:x2]
        else:
            # Use center crop of bbox to avoid background contamination
            bw = x2 - x1
            bh = y2 - y1
            crop_x1 = int(x1 + bw * 0.15)
            crop_x2 = int(x1 + bw * 0.85)
            crop_y1 = int(y1 + bh * 0.15)
            crop_y2 = int(y1 + bh * 0.85)
            if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                x1, x2, y1, y2 = crop_x1, crop_x2, crop_y1, crop_y2
            region_mask = np.ones((y2 - y1, x2 - x1), dtype=bool)

        region_depth = depth_map[y1:y2, x1:x2][region_mask]

        # Filter invalid values
        valid = region_depth[(region_depth > 0.01) & np.isfinite(region_depth)]

        if len(valid) < 3:
            return None

        return float(np.median(valid))
