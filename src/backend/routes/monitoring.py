"""
Monitoring Control Routes Module

Provides control endpoints to start, stop, pause, resume, seek, upload video,
and inspect the central monitoring engine.
"""

import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel

from src.backend.engine import engine
from src.incident.config import PROJECT_ROOT

router = APIRouter(prefix="/api/monitoring", tags=["Monitoring Control"])

UPLOADED_VIDEOS_DIR = PROJECT_ROOT / "data" / "uploaded_videos"
UPLOADED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB
SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


class StartWebcamRequest(BaseModel):
    camera_index: Optional[int] = None


class StartVideoRequest(BaseModel):
    video_id: Optional[str] = None
    file_path: Optional[str] = None
    filename: Optional[str] = None


class SeekRequest(BaseModel):
    seconds: float


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent directory traversal or invalid characters."""
    base = os.path.basename(filename)
    safe = re.sub(r"[^\w\.-]", "_", base)
    return safe or "video.mp4"


def format_seconds(seconds: float) -> str:
    """Format seconds into HH:MM:SS string."""
    s = max(0, int(seconds))
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}"


@router.get("/status")
def get_monitoring_status():
    """Get current monitoring engine status and live telemetry."""
    return {
        "is_running": engine.is_running,
        "input_source": engine.input_source_mode,
        "session_id": engine.active_session_id,
        "is_paused": engine._is_paused,
        "camera_index": engine.camera_index,
        "fps": round(engine.current_fps, 1),
        "latency_ms": round(engine.current_latency_ms, 1),
        "frame_count": engine.frame_count,
        "video_info": engine._latest_telemetry.get("video_info"),
        "session_summary": engine.session_summary,
        "telemetry": engine.get_latest_telemetry(),
        "models": engine.model_status,
    }


@router.post("/start")
def start_monitoring(body: Optional[StartWebcamRequest] = None):
    """
    Start the central CCTV capture and inference pipeline for webcam.
    (Preserves legacy endpoint contract).
    """
    if engine.is_running:
        if engine.input_source_mode == "uploaded_video":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A monitoring session is already active. Stop the current session before starting webcam monitoring.",
            )
        return {
            "success": True,
            "is_running": engine.is_running,
            "camera_index": engine.camera_index,
            "input_source": "webcam",
            "session_id": engine.active_session_id,
        }

    idx = body.camera_index if body else None
    success = engine.start_webcam(camera_index=idx)
    return {
        "success": success,
        "is_running": engine.is_running,
        "camera_index": engine.camera_index,
        "input_source": "webcam",
        "session_id": engine.active_session_id,
    }


@router.post("/stop")
def stop_monitoring():
    """Stop the current monitoring session (webcam or uploaded video)."""
    summary = engine.session_summary
    success = engine.stop()
    return {
        "success": success,
        "is_running": engine.is_running,
        "session_summary": summary or engine.session_summary,
    }


@router.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file, validate its readability via OpenCV, extract metadata,
    and save to safe storage.
    """
    original_name = file.filename or "uploaded_video.mp4"
    ext = Path(original_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    file_id = uuid.uuid4().hex[:12]
    safe_name = sanitize_filename(original_name)
    stored_filename = f"{file_id}_{safe_name}"
    target_path = UPLOADED_VIDEOS_DIR / stored_filename

    # Stream write to disk and check file size limit
    total_bytes = 0
    try:
        with open(target_path, "wb") as f_out:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    f_out.close()
                    if target_path.exists():
                        target_path.unlink()
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum upload size of {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB.",
                    )
                f_out.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {e}",
        )

    # Validate video with OpenCV
    cap = cv2.VideoCapture(str(target_path))
    if not cap.isOpened():
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to process this video. The file may be unsupported or corrupted.",
        )

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    # Test read first frame
    ret, test_frame = cap.read()
    cap.release()

    if not ret or test_frame is None or frame_count <= 0:
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to process this video. The file may be unsupported or corrupted.",
        )

    duration_sec = frame_count / fps if fps > 0 else 0.0
    size_mb = round(total_bytes / (1024 * 1024), 2)

    return {
        "success": True,
        "video_id": file_id,
        "stored_filename": stored_filename,
        "filename": original_name,
        "file_path": str(target_path.relative_to(PROJECT_ROOT).as_posix()),
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_seconds": round(duration_sec, 2),
        "duration_str": format_seconds(duration_sec),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "size_mb": size_mb,
    }


@router.post("/start-video")
def start_video_monitoring(body: StartVideoRequest):
    """
    Start processing an uploaded video through the central inference pipeline.
    """
    if engine.is_running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A monitoring session is already active. Stop the current session before starting another video.",
        )

    # Resolve target video path
    target_path: Optional[Path] = None
    filename: Optional[str] = body.filename

    if body.video_id:
        # Search for file starting with video_id in UPLOADED_VIDEOS_DIR
        matches = list(UPLOADED_VIDEOS_DIR.glob(f"{body.video_id}_*"))
        if matches:
            target_path = matches[0]
            if not filename:
                filename = target_path.name[len(body.video_id) + 1 :]
    elif body.file_path:
        candidate = (PROJECT_ROOT / body.file_path).resolve()
        # Prevent path traversal
        if str(candidate).startswith(str(PROJECT_ROOT.resolve())) and candidate.is_file():
            target_path = candidate
            if not filename:
                filename = candidate.name

    if not target_path or not target_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video file not found or invalid reference.",
        )

    success = engine.start_video(target_path, filename=filename)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to initialize video processing pipeline.",
        )

    return {
        "success": True,
        "session_id": engine.active_session_id,
        "input_source": "uploaded_video",
        "filename": engine._video_filename,
    }


@router.post("/pause")
def pause_video():
    """Pause uploaded video monitoring."""
    if not engine.is_running or engine.input_source_mode != "uploaded_video":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot pause: no active uploaded video monitoring session.",
        )
    success = engine.pause()
    return {"success": success, "status": "PAUSED"}


@router.post("/resume")
def resume_video():
    """Resume paused uploaded video monitoring."""
    if not engine.is_running or engine.input_source_mode != "uploaded_video":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot resume: no active uploaded video monitoring session.",
        )
    success = engine.resume()
    return {"success": success, "status": "PROCESSING"}


@router.post("/seek")
def seek_video(body: SeekRequest):
    """Seek to a specific playback second in the active uploaded video."""
    if not engine.is_running or engine.input_source_mode != "uploaded_video":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot seek: no active uploaded video monitoring session.",
        )
    success = engine.seek(body.seconds)
    return {"success": success, "target_seconds": body.seconds}


@router.get("/summary")
def get_session_summary():
    """Get the completion summary of the last or current monitoring session."""
    return {
        "summary": engine.session_summary,
        "session_id": engine.active_session_id,
        "is_running": engine.is_running,
    }
