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

    # Source & video timeline tracking
    input_source: str = "webcam"
    video_filename: Optional[str] = None
    video_time_start: Optional[str] = None
    video_time_end: Optional[str] = None
    video_duration: float = 0.0
    session_id: Optional[str] = None
    _start_video_seconds: Optional[float] = None

    def finalize(
        self,
        end_time: Optional[datetime] = None,
        video_time_str: Optional[str] = None,
        video_time_seconds: Optional[float] = None,
    ):
        """Mark this event as finalized."""
        self.end_time = end_time or datetime.now()
        if self.input_source == "uploaded_video" and video_time_seconds is not None and self._start_video_seconds is not None:
            self.video_time_end = video_time_str or self.end_time.strftime("%H:%M:%S")
            self.video_duration = max(0.0, video_time_seconds - self._start_video_seconds)
            self.duration_seconds = self.video_duration
        else:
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
            "input_source": self.input_source,
            "video_filename": self.video_filename,
            "video_time_start": self.video_time_start,
            "video_time_end": self.video_time_end,
            "video_duration": round(self.video_duration, 1),
            "session_id": self.session_id,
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
        current_time: Optional[datetime] = None,
        video_time_str: Optional[str] = None,
        video_time_seconds: Optional[float] = None,
        input_source: str = "webcam",
        video_filename: Optional[str] = None,
        session_id: Optional[str] = None,
        source_fps: float = VIDEO_FPS,
    ) -> Optional[IncidentEvent]:
        """
        Update the incident manager with the latest detection state.

        Returns a finalized IncidentEvent if one was just completed, else None.
        """
        now = current_time or datetime.now()
        has_suspicious = len(confirmed_suspicious_labels) > 0

        if has_suspicious:
            # ── Suspicious objects are currently confirmed ────────────────
            if self._current_event is None:
                # Start a new event
                self._event_counter += 1
                if input_source == "uploaded_video":
                    event_id = f"INC-VID-{datetime.now().strftime('%Y%m%d')}-{self._event_counter:03d}"
                else:
                    event_id = f"INC-{now.strftime('%Y%m%d-%H%M%S')}-{self._event_counter:03d}"

                self._current_event = IncidentEvent(
                    event_id=event_id,
                    start_time=now,
                    last_suspicious_frame=frame_num,
                    input_source=input_source,
                    video_filename=video_filename,
                    video_time_start=video_time_str or now.strftime("%H:%M:%S"),
                    session_id=session_id,
                    _start_video_seconds=video_time_seconds if video_time_seconds is not None else 0.0,
                )
                logger.info(
                    f"[INCIDENT] Event started: {event_id} (source={input_source}, time={video_time_str or now.strftime('%H:%M:%S')})"
                )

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
            effective_fps = source_fps if (source_fps and source_fps > 0) else VIDEO_FPS
            grace_frames = int(self.grace_period_seconds * effective_fps)

            if frames_since >= grace_frames:
                # Grace period expired — finalize
                finalized = self._finalize_current(now, video_time_str, video_time_seconds)
                return finalized

        return None

    def _finalize_current(
        self,
        now: datetime,
        video_time_str: Optional[str] = None,
        video_time_seconds: Optional[float] = None,
    ) -> IncidentEvent:
        """Finalize the current event and return it."""
        evt = self._current_event
        evt.finalize(now, video_time_str=video_time_str, video_time_seconds=video_time_seconds)
        self.completed_events.append(evt)
        self._current_event = None
        timing_info = (
            f"video time: {evt.video_time_start} - {evt.video_time_end}"
            if evt.input_source == "uploaded_video"
            else f"wall time: {evt.start_time.strftime('%H:%M:%S')}"
        )
        logger.info(
            f"[INCIDENT] Event finalized: {evt.event_id} "
            f"({evt.duration_seconds:.1f}s, {timing_info}, labels={evt.suspicious_labels})"
        )
        return evt

    def finalize_active(
        self,
        current_time: Optional[datetime] = None,
        video_time_str: Optional[str] = None,
        video_time_seconds: Optional[float] = None,
    ) -> Optional[IncidentEvent]:
        """Force-finalize any active event (used during EOF or application shutdown)."""
        if self._current_event is not None:
            now = current_time or datetime.now()
            return self._finalize_current(now, video_time_str, video_time_seconds)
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
