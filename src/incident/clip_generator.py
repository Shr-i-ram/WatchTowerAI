"""
Incident Clip Generator (Stage 6)

Converts an EventRecording (list of annotated frames) into an MP4 video file
suitable for email attachment and evidence review.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.incident.config import (
    CLIP_CODEC,
    CLIP_FILE_EXTENSION,
    INCIDENTS_DIR,
    VIDEO_FPS,
)
from src.incident.video_buffer import EventRecording

logger = logging.getLogger(__name__)


class IncidentClipGenerator:
    """Generates MP4 incident clips from event recordings."""

    def __init__(self, output_dir: Path = INCIDENTS_DIR, fps: int = VIDEO_FPS):
        self.output_dir = output_dir
        self.fps = fps
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, event_id: str, recording: EventRecording) -> Optional[str]:
        """
        Generate an MP4 clip from an event recording.

        Args:
            event_id: Unique event identifier (used in filename).
            recording: The EventRecording containing pre/event/post frames.

        Returns:
            Path to the generated MP4 file, or None on failure.
        """
        frames = recording.all_frames
        if not frames:
            logger.warning(f"[CLIP] No frames to write for {event_id}")
            return None

        clip_path = self.output_dir / f"{event_id}{CLIP_FILE_EXTENSION}"

        try:
            # Get frame dimensions from the first frame
            first_frame = frames[0].frame
            h, w = first_frame.shape[:2]

            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*CLIP_CODEC)
            writer = cv2.VideoWriter(str(clip_path), fourcc, self.fps, (w, h))

            if not writer.isOpened():
                logger.error(f"[CLIP] Failed to open VideoWriter for {clip_path}")
                return None

            for bf in frames:
                frame = bf.frame
                # Ensure frame is correct size
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                # Ensure frame is BGR (OpenCV format)
                if frame.shape[-1] == 3:
                    writer.write(frame)

            writer.release()

            # Verify the file was created and has content
            if clip_path.exists() and clip_path.stat().st_size > 0:
                size_mb = clip_path.stat().st_size / (1024 * 1024)
                duration = len(frames) / self.fps
                logger.info(
                    f"[CLIP] Raw clip generated: {clip_path.name} "
                    f"({duration:.1f}s, {len(frames)} frames, {size_mb:.1f} MB)"
                )
                # Transcode to browser-compatible H.264 (AVC) with +faststart
                web_clip_path = ensure_browser_compatible_h264(clip_path)
                return str(web_clip_path)
            else:
                logger.error(f"[CLIP] Generated file is empty: {clip_path}")
                return None

        except Exception as e:
            logger.error(f"[CLIP] Failed to generate clip for {event_id}: {e}")
            return None


def ensure_browser_compatible_h264(video_path: Path) -> Path:
    """
    Ensure the video at video_path is encoded using H.264 (libx264) with +faststart
    so that modern web browsers (Chrome, Edge, Firefox, Safari) can decode and scrub it.

    Returns the path to the H.264 browser-compatible MP4 file.
    """
    if not video_path.exists() or video_path.stat().st_size == 0:
        return video_path

    # If already an _h264 file, return directly
    if "_h264" in video_path.stem:
        return video_path

    h264_path = video_path.with_name(f"{video_path.stem}_h264{video_path.suffix}")
    if h264_path.exists() and h264_path.stat().st_size > 0:
        return h264_path

    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", str(video_path),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(h264_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode == 0 and h264_path.exists() and h264_path.stat().st_size > 0:
            logger.info(
                f"[CLIP] Transcoded {video_path.name} to browser-compatible H.264 "
                f"({h264_path.stat().st_size / 1024 / 1024:.1f} MB)"
            )
            return h264_path
        else:
            logger.warning(f"[CLIP] FFmpeg transcode non-zero exit: {proc.stderr}")
            return video_path
    except Exception as e:
        logger.warning(f"[CLIP] Could not transcode to H.264: {e}")
        return video_path
