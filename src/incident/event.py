"""
Incident Event Lifecycle Management (Stage 6)

Manages the start, continuation, and finalization of suspicious-object
incident events. Each continuous suspicious-object episode produces
exactly one IncidentEvent, which is finalized after a configurable
grace period once detections stop.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

from src.incident.config import (
    EVENT_GRACE_PERIOD_SECONDS,
    INCIDENTS_DIR,
    VIDEO_FPS,
)

logger = logging.getLogger(__name__)


@dataclass
class IncidentEvent:
    """A single continuous suspicious-object incident."""

    event_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_seconds: float = 0.0

    # Suspicious objects detected during this event
    suspicious_labels: Set[str] = field(default_factory=set)

    # Confidence info per label: label → highest confidence seen
    label_confidences: Dict[str, float] = field(default_factory=dict)

    # Individuals observed during the event
    observed_identities: Set[str] = field(default_factory=set)
    has_unknown_person: bool = False

    # Event state
    is_active: bool = True
    last_suspicious_frame: int = 0

    # Paths to generated artifacts (filled after finalization)
    video_clip_path: Optional[str] = None
    report_path: Optional[str] = None
    summary_text: Optional[str] = None

    def finalize(self, end_time: Optional[datetime] = None):
        """Mark this event as finalized."""
        self.end_time = end_time or datetime.now()
        self.duration_seconds = (self.end_time - self.start_time).total_seconds()
        self.is_active = False

    def to_dict(self) -> dict:
        """Serialize to dictionary for JSON storage."""
        return {
            "event_id": self.event_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": round(self.duration_seconds, 1),
            "suspicious_labels": sorted(self.suspicious_labels),
            "label_confidences": {k: round(v, 3) for k, v in self.label_confidences.items()},
            "observed_identities": sorted(self.observed_identities),
            "has_unknown_person": self.has_unknown_person,
            "video_clip_path": self.video_clip_path,
            "report_path": self.report_path,
            "summary_text": self.summary_text,
        }


class IncidentManager:
    """
    Manages the lifecycle of suspicious-object incident events.

    Call `update()` each inference cycle with the current set of confirmed
    suspicious labels and observed track identities. The manager handles:
    - Starting a new event when suspicious objects are first confirmed
    - Continuing the event while detections persist
    - Applying a grace period before finalizing
    - Producing one finalized IncidentEvent per continuous episode
    """

    def __init__(
        self,
        grace_period_seconds: float = EVENT_GRACE_PERIOD_SECONDS,
    ):
        self.grace_period_seconds = grace_period_seconds
        self._current_event: Optional[IncidentEvent] = None
        self._event_counter: int = 0
        self._last_suspicious_frame: int = 0
        self.completed_events: List[IncidentEvent] = []

    @property
    def active_event(self) -> Optional[IncidentEvent]:
        """Return the currently active incident event, if any."""
        return self._current_event

    @property
    def is_event_active(self) -> bool:
        return self._current_event is not None and self._current_event.is_active

    def update(
        self,
        confirmed_suspicious_labels: Set[str],
        frame_num: int,
        label_confidences: Optional[Dict[str, float]] = None,
        observed_identities: Optional[Set[str]] = None,
        has_unknown_person: bool = False,
    ) -> Optional[IncidentEvent]:
        """
        Update the incident manager with the latest detection state.

        Returns a finalized IncidentEvent if one was just completed, else None.
        """
        now = datetime.now()
        has_suspicious = len(confirmed_suspicious_labels) > 0

        if has_suspicious:
            # ── Suspicious objects are currently confirmed ────────────────
            if self._current_event is None:
                # Start a new event
                self._event_counter += 1
                event_id = f"INC-{now.strftime('%Y%m%d-%H%M%S')}-{self._event_counter:03d}"
                self._current_event = IncidentEvent(
                    event_id=event_id,
                    start_time=now,
                    last_suspicious_frame=frame_num,
                )
                logger.info(f"[INCIDENT] Event started: {event_id}")

            # Update the active event
            evt = self._current_event
            evt.suspicious_labels.update(confirmed_suspicious_labels)
            evt.last_suspicious_frame = frame_num

            if label_confidences:
                for label, conf in label_confidences.items():
                    if label in confirmed_suspicious_labels:
                        prev = evt.label_confidences.get(label, 0.0)
                        evt.label_confidences[label] = max(prev, conf)

            if observed_identities:
                evt.observed_identities.update(observed_identities)
            if has_unknown_person:
                evt.has_unknown_person = True

            self._last_suspicious_frame = frame_num

        elif self._current_event is not None:
            # ── No suspicious objects this frame, but event is active ─────
            frames_since = frame_num - self._last_suspicious_frame
            grace_frames = int(self.grace_period_seconds * VIDEO_FPS)

            if frames_since >= grace_frames:
                # Grace period expired — finalize
                finalized = self._finalize_current(now)
                return finalized

        return None

    def _finalize_current(self, now: datetime) -> IncidentEvent:
        """Finalize the current event and return it."""
        evt = self._current_event
        evt.finalize(now)
        self.completed_events.append(evt)
        self._current_event = None
        logger.info(
            f"[INCIDENT] Event finalized: {evt.event_id} "
            f"({evt.duration_seconds:.1f}s, labels={evt.suspicious_labels})"
        )
        return evt

    def finalize_active(self) -> Optional[IncidentEvent]:
        """Force-finalize any active event (used during application shutdown)."""
        if self._current_event is not None:
            return self._finalize_current(datetime.now())
        return None

    def save_event_report(self, event: IncidentEvent, incidents_dir: Path):
        """Save the event metadata as a JSON report file."""
        incidents_dir.mkdir(parents=True, exist_ok=True)
        report_path = incidents_dir / f"{event.event_id}.json"
        with open(report_path, "w") as f:
            json.dump(event.to_dict(), f, indent=2)
        event.report_path = str(report_path)
        logger.info(f"[INCIDENT] Report saved: {report_path}")
        return report_path
