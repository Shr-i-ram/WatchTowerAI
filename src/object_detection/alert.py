"""
Object Suspicion Alert State (Stage 4)

Manages temporal confirmation for OBJECT SUSPICIOUS ALERTS.
A suspicious object must appear consistently across multiple recent
inference frames before being confirmed as an alert.
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Set, Tuple

from src.object_detection.config import (
    OBJECT_ALERT_CONFIRM_FRAMES,
    OBJECT_ALERT_HISTORY_SIZE,
)

logger = logging.getLogger(__name__)


@dataclass
class ObjectAlertState:
    """
    Temporal state manager for object-based suspicion alerts.

    Maintains a sliding window of recent suspicious-object detections.
    An OBJECT SUSPICIOUS ALERT is raised when a suspicious label appears
    in at least `confirm_frames` of the last `history_size` inference rounds.
    """

    confirm_frames: int = OBJECT_ALERT_CONFIRM_FRAMES
    history_size: int = OBJECT_ALERT_HISTORY_SIZE

    # Sliding window of sets — each entry is the set of suspicious labels
    # detected in one inference round.
    _history: Deque[Set[str]] = field(default_factory=lambda: deque(maxlen=OBJECT_ALERT_HISTORY_SIZE))

    # Currently confirmed suspicious labels
    confirmed_suspicious: Set[str] = field(default_factory=set)

    def update(self, detected_suspicious_labels: Set[str]) -> Set[str]:
        """
        Update the history with new detections and recompute confirmed alerts.

        Args:
            detected_suspicious_labels: Set of suspicious labels found in
                the current inference round (may be empty).

        Returns:
            The updated set of confirmed suspicious labels.
        """
        self._history.append(detected_suspicious_labels)

        # Count how many recent frames each label appeared in
        label_counts: dict[str, int] = {}
        for frame_labels in self._history:
            for label in frame_labels:
                label_counts[label] = label_counts.get(label, 0) + 1

        # A label is confirmed if it appeared in >= confirm_frames of recent frames
        self.confirmed_suspicious = {
            label for label, count in label_counts.items()
            if count >= self.confirm_frames
        }

        return self.confirmed_suspicious

    def reset(self):
        """Reset all alert state."""
        self._history.clear()
        self.confirmed_suspicious = set()
