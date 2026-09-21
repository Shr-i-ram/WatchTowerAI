"""
YOLOE Prompt-Free Object Detector (Stage 4)

Loads YOLOE-26L-Seg-PF once and runs prompt-free inference on webcam frames.
The model freely detects objects from its complete built-in vocabulary
(4585 classes) without any custom prompts or class restrictions.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLOE

from src.object_detection.config import (
    YOLOE_MODEL_NAME,
    YOLOE_CONFIDENCE_THRESHOLD,
    is_suspicious_object,
)

logger = logging.getLogger(__name__)


@dataclass
class DetectedObject:
    """A single object detection from YOLOE."""

    label: str               # Native label from the model (e.g., "knife")
    confidence: float        # Detection confidence (0.0–1.0)
    bbox: np.ndarray         # Bounding box [x1, y1, x2, y2] in pixel coords
    is_suspicious: bool      # Whether label is in the suspicious-object list
    mask: Optional[np.ndarray] = None  # Optional segmentation mask (H, W) bool


class ObjectDetector:
    """
    YOLOE prompt-free object detector.

    Loads the model once at startup and provides inference methods
    for webcam frames. Does NOT call set_classes() — runs in native
    prompt-free mode with the full 4585-class vocabulary.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        confidence_threshold: float = YOLOE_CONFIDENCE_THRESHOLD,
    ):
        """
        Args:
            device: "cuda", "cpu", or None for auto-detect.
            confidence_threshold: Minimum confidence to include a detection.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.confidence_threshold = confidence_threshold
        self.model: Optional[YOLOE] = None
        self._loaded = False

    def load(self) -> str:
        """
        Load the YOLOE model in prompt-free mode.

        Returns:
            Device string where the model is loaded.
        """
        if self._loaded:
            return self.device

        logger.info(f"Loading YOLOE-26L-Seg-PF on {self.device}...")

        try:
            self.model = YOLOE(YOLOE_MODEL_NAME)
            # Explicitly do NOT call model.set_classes() — prompt-free mode

            # Move to device if CUDA
            if self.device == "cuda":
                # ultralytics handles device placement internally,
                # but we ensure CUDA is used
                pass

            self._loaded = True
            num_classes = len(self.model.names) if self.model.names else 0
            logger.info(
                f"YOLOE loaded: {num_classes} classes, device={self.device}"
            )
            return self.device

        except Exception as e:
            logger.error(f"Failed to load YOLOE model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Run prompt-free object detection on a single frame.

        Args:
            frame: BGR image from webcam (H, W, 3).

        Returns:
            List of DetectedObject instances.
        """
        if not self._loaded or self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections: List[DetectedObject] = []

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()

            # Get class labels from the result
            names = results[0].names  # {class_idx: label_str}

            # Get class indices
            cls_indices = boxes.cls.cpu().numpy().astype(int)

            # Get segmentation masks if available
            masks = None
            if results[0].masks is not None and len(results[0].masks) > 0:
                masks = results[0].masks.data.cpu().numpy()  # (N, H, W)

            for i in range(len(xyxy)):
                cls_idx = int(cls_indices[i])
                label = names.get(cls_idx, f"class_{cls_idx}")
                conf = float(confs[i])
                bbox = xyxy[i]

                # Extract mask for this detection if available
                det_mask = None
                if masks is not None and i < len(masks):
                    # masks[i] is (H, W) float, threshold to bool
                    det_mask = masks[i] > 0.5

                detections.append(
                    DetectedObject(
                        label=label,
                        confidence=conf,
                        bbox=bbox,
                        is_suspicious=is_suspicious_object(label),
                        mask=det_mask,
                    )
                )

        return detections

    @property
    def loaded(self) -> bool:
        return self._loaded
