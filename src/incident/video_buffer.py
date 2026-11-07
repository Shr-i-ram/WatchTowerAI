"""
Rolling Video Buffer (Stage 6)

Maintains an in-memory rolling buffer of recent annotated webcam frames.
When a suspicious-object event begins, the pre-event buffer is preserved,
and frames continue to be collected throughout and after the event.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

import numpy as np

from src.incident.config import VIDEO_BUFFER_SECONDS, VIDEO_FPS

logger = logging.getLogger(__name__)


@dataclass
class BufferedFrame:
    """A single frame with its capture timestamp."""
    frame: np.ndarray
    timestamp: float  # time.time() at capture


@dataclass
class EventRecording:
    """
    Collects frames for a single incident event.
    Combines pre-event buffer + event duration + post-event buffer.
    """
    pre_event_frames: List[BufferedFrame] = field(default_factory=list)
    event_frames: List[BufferedFrame] = field(default_factory=list)
    post_event_frames: List[BufferedFrame] = field(default_factory=list)

    @property
    def all_frames(self) -> List[BufferedFrame]:
        """Return all frames in chronological order."""
        return self.pre_event_frames + self.event_frames + self.post_event_frames

    @property
    def total_frame_count(self) -> int:
        return len(self.all_frames)


class RollingVideoBuffer:
    """
    Continuously retains the most recent N seconds of webcam frames.

    When an event starts, call `start_event()` to snapshot the current
    buffer as pre-event footage. Then call `push_event_frame()` to collect
    frames during the event. Finally call `finalize_event()` to capture
    any post-event padding and return the complete recording.
    """

    def __init__(
        self,
        buffer_seconds: int = VIDEO_BUFFER_SECONDS,
        fps: int = VIDEO_FPS,
        pre_event_padding_seconds: int = 3,
        post_event_padding_seconds: int = 3,
    ):
        max_frames = buffer_seconds * fps
        self._buffer: Deque[BufferedFrame] = deque(maxlen=max_frames)
        self._fps = fps
        self._pre_padding_frames = pre_event_padding_seconds * fps
        self._post_padding_frames = post_event_padding_seconds * fps
        self._active_recording: Optional[EventRecording] = None
        self._in_post_event: bool = False
        self._post_event_remaining: int = 0

    def push(self, frame: np.ndarray, timestamp: Optional[float] = None):
        """Add a frame to the rolling buffer (called every frame)."""
        ts = timestamp if timestamp is not None else time.time()
        self._buffer.append(BufferedFrame(frame=frame.copy(), timestamp=ts))

        # Collect post-event frames if we're in the post-event phase
        if self._active_recording is not None and self._in_post_event and self._post_event_remaining > 0:
            self._active_recording.post_event_frames.append(
                BufferedFrame(frame=frame.copy(), timestamp=ts)
            )
            self._post_event_remaining -= 1

    def start_event(self):
        """
        Snapshot the current rolling buffer as pre-event footage
        and begin recording event frames.
        """
        # Take the most recent N frames as pre-event context
        pre_frames = list(self._buffer)[-self._pre_padding_frames:]

        self._active_recording = EventRecording(pre_event_frames=pre_frames)
        self._in_post_event = False
        self._post_event_remaining = 0
        logger.info(
            f"[VIDEO BUFFER] Event recording started with {len(pre_frames)} pre-event frames"
        )

    def push_event_frame(self, frame: np.ndarray, timestamp: Optional[float] = None):
        """Add a frame during the active event."""
        if self._active_recording is not None and not self._in_post_event:
            ts = timestamp if timestamp is not None else time.time()
            self._active_recording.event_frames.append(
                BufferedFrame(frame=frame.copy(), timestamp=ts)
            )

    def begin_post_event(self):
        """Start collecting post-event padding frames."""
        if self._active_recording is not None and not self._in_post_event:
            self._in_post_event = True
            self._post_event_remaining = self._post_padding_frames
            logger.info(
                f"[VIDEO BUFFER] Entering post-event phase ({self._post_padding_frames} frames to collect)"
            )

    @property
    def is_post_event_complete(self) -> bool:
        """Check if post-event padding has been fully collected."""
        return (
            self._active_recording is not None
            and self._in_post_event
            and self._post_event_remaining <= 0
        )

    def finalize_event(self) -> Optional[EventRecording]:
        """
        Finalize and return the complete event recording.
        Returns None if no event is being recorded.
        """
        recording = self._active_recording
        self._active_recording = None
        self._in_post_event = False
        self._post_event_remaining = 0

        if recording is not None:
            total = recording.total_frame_count
            pre = len(recording.pre_event_frames)
            event = len(recording.event_frames)
            post = len(recording.post_event_frames)
            logger.info(
                f"[VIDEO BUFFER] Event recording finalized: "
                f"{total} frames (pre={pre}, event={event}, post={post})"
            )

        return recording

    @property
    def is_recording(self) -> bool:
        return self._active_recording is not None
