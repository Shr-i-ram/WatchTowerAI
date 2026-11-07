"""
Input Source Abstraction Module

Provides a unified interface for streaming frames into the monitoring engine
from either a physical live webcam or an uploaded video file.

Guarantees:
- Timeline abstraction: webcam uses wall-clock time; video files use video timeline position.
- Thread-safe control: play, pause, seek, and graceful EOF detection.
- Frame metadata: associated timestamp (seconds, str, datetime), resolution, FPS, and source info.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from pathlib import Path
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def format_hhmmss(seconds: float) -> str:
    """Format seconds into HH:MM:SS string."""
    if seconds < 0:
        seconds = 0.0
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass
class InputFrame:
    """A single frame from an input source with timeline metadata."""
    frame: np.ndarray
    frame_number: int
    timestamp_seconds: float
    timestamp_datetime: datetime
    timestamp_str: str
    is_live: bool


class InputSource(ABC):
    """Abstract base class for monitoring video input sources."""

    source_type: str = "unknown"
    source_name: str = "Unknown"
    fps: float = 30.0
    total_frames: Optional[int] = None
    duration_seconds: Optional[float] = None
    width: int = 1280
    height: int = 720
    is_live: bool = True

    @abstractmethod
    def open(self) -> bool:
        """Open and prepare the video capture source."""
        pass

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[InputFrame]]:
        """
        Read the next frame with timeline metadata.
        Returns:
            Tuple of (success, InputFrame or None).
            If success is False and is_eof is True, source has reached the end.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Release underlying camera or video handles."""
        pass

    def pause(self) -> None:
        """Pause playback / reading."""
        pass

    def resume(self) -> None:
        """Resume playback / reading."""
        pass

    def seek(self, target_seconds: float) -> bool:
        """Seek to a specific time offset in seconds."""
        return False

    @property
    def is_paused(self) -> bool:
        return False

    @property
    def is_eof(self) -> bool:
        return False


class WebcamInput(InputSource):
    """Live camera input source using OpenCV VideoCapture."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.source_type = "webcam"
        self.source_name = f"Webcam {camera_index}"
        self.is_live = True
        self.cap: Optional[cv2.VideoCapture] = None
        self._frame_count = 0
        self._start_time = time.time()
        self.fps = 30.0
        self.total_frames = None
        self.duration_seconds = None

    def open(self) -> bool:
        logger.info(f"[INPUT] Opening webcam index {self.camera_index}...")
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            logger.error(f"[INPUT] Failed to open webcam at index {self.camera_index}")
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cam_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if cam_fps and cam_fps > 0:
            self.fps = float(cam_fps)

        self.width = actual_w if actual_w > 0 else self.width
        self.height = actual_h if actual_h > 0 else self.height
        self._frame_count = 0
        self._start_time = time.time()
        logger.info(f"[INPUT] Webcam opened: {self.width}x{self.height} @ {self.fps:.1f} FPS")
        return True

    def read(self) -> Tuple[bool, Optional[InputFrame]]:
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None

        now = datetime.now()
        self._frame_count += 1
        elapsed = time.time() - self._start_time

        input_frame = InputFrame(
            frame=frame,
            frame_number=self._frame_count,
            timestamp_seconds=elapsed,
            timestamp_datetime=now,
            timestamp_str=now.strftime("%H:%M:%S"),
            is_live=True,
        )
        return True, input_frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("[INPUT] Webcam released.")


class VideoFileInput(InputSource):
    """
    Uploaded video file input source.
    Provides precise video timeline tracking, play/pause state, and seeking.
    """

    def __init__(
        self,
        video_path: Path,
        filename: Optional[str] = None,
        pace_playback: bool = True,
    ):
        self.video_path = Path(video_path)
        self.filename = filename or self.video_path.name
        self.source_type = "uploaded_video"
        self.source_name = self.filename
        self.is_live = False
        self.pace_playback = pace_playback

        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._is_paused = False
        self._is_eof = False
        self._current_frame_idx = 0
        self._last_read_wall_time = 0.0
        self._base_anchor_date = datetime.now().date()

        self.fps = 30.0
        self.total_frames = 0
        self.duration_seconds = 0.0
        self.width = 1280
        self.height = 720

    @property
    def resolution(self) -> Tuple[int, int]:
        """Return (width, height) tuple."""
        return (self.width, self.height)

    def open(self) -> bool:
        logger.info(f"[INPUT] Opening uploaded video: {self.video_path}")
        if not self.video_path.exists():
            logger.error(f"[INPUT] Video file does not exist: {self.video_path}")
            return False

        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            logger.error(f"[INPUT] OpenCV failed to open video file: {self.video_path}")
            return False

        # Read native metadata
        fps_val = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps_val) if (fps_val and fps_val > 0) else 30.0

        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.total_frames = max(0, total_frames)
        self.duration_seconds = self.total_frames / self.fps if self.fps > 0 else 0.0

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = w if w > 0 else 1280
        self.height = h if h > 0 else 720

        self._current_frame_idx = 0
        self._is_paused = False
        self._is_eof = False
        self._last_read_wall_time = time.perf_counter()

        logger.info(
            f"[INPUT] Video file opened: {self.filename} | "
            f"{self.width}x{self.height} @ {self.fps:.2f} FPS | "
            f"Frames: {self.total_frames} | Duration: {format_hhmmss(self.duration_seconds)}"
        )
        return True

    def read(self) -> Tuple[bool, Optional[InputFrame]]:
        with self._lock:
            if self.cap is None or not self.cap.isOpened():
                return False, None

            if self._is_paused:
                return False, None

            # Frame pacing: if reading faster than native FPS, pace to avoid overwhelming MJPEG stream
            if self.pace_playback and self.fps > 0:
                target_dt = 1.0 / self.fps
                now = time.perf_counter()
                elapsed = now - self._last_read_wall_time
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
                self._last_read_wall_time = time.perf_counter()

            pos_before = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            ret, frame = self.cap.read()
            if not ret or frame is None:
                self._is_eof = True
                logger.info(f"[INPUT] Reached end of video file: {self.filename}")
                return False, None

            self._current_frame_idx = pos_before + 1
            timestamp_sec = pos_before / self.fps if self.fps > 0 else 0.0

            # Construct video timeline datetime (anchored to today at 00:00:00 + video seconds)
            # so strftime("%H:%M:%S") strictly outputs the video playback time (e.g. 00:03:42)
            base_dt = datetime.combine(self._base_anchor_date, datetime.min.time())
            timestamp_dt = base_dt + timedelta(seconds=timestamp_sec)
            timestamp_str = format_hhmmss(timestamp_sec)

            input_frame = InputFrame(
                frame=frame,
                frame_number=self._current_frame_idx,
                timestamp_seconds=timestamp_sec,
                timestamp_datetime=timestamp_dt,
                timestamp_str=timestamp_str,
                is_live=False,
            )
            return True, input_frame

    def pause(self) -> None:
        with self._lock:
            self._is_paused = True
            logger.info(f"[INPUT] Video playback paused at frame {self._current_frame_idx}")

    def resume(self) -> None:
        with self._lock:
            self._is_paused = False
            self._last_read_wall_time = time.perf_counter()
            logger.info(f"[INPUT] Video playback resumed at frame {self._current_frame_idx}")

    def seek(self, target_seconds: float) -> bool:
        with self._lock:
            if self.cap is None or not self.cap.isOpened():
                return False

            target_seconds = max(0.0, min(target_seconds, self.duration_seconds or 0.0))
            target_frame = int(target_seconds * self.fps)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            self._current_frame_idx = target_frame
            self._is_eof = False
            self._last_read_wall_time = time.perf_counter()
            logger.info(
                f"[INPUT] Seeked to {format_hhmmss(target_seconds)} (frame {target_frame}/{self.total_frames})"
            )
            return True

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._is_paused

    @property
    def is_eof(self) -> bool:
        with self._lock:
            return self._is_eof

    @property
    def current_position_seconds(self) -> float:
        with self._lock:
            if self.fps > 0:
                return self._current_frame_idx / self.fps
            return 0.0

    @property
    def current_position_str(self) -> str:
        return format_hhmmss(self.current_position_seconds)

    def close(self) -> None:
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
                logger.info(f"[INPUT] Video file released: {self.filename}")
