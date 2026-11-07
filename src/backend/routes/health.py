"""
System Health Routes Module

Provides telemetry endpoint returning real-time health metrics of camera,
inference performance, AI models, hardware (GPU/CPU/RAM), and storage.
"""

from fastapi import APIRouter

from src.backend.engine import engine
from src.backend.health import health_collector

router = APIRouter(prefix="/api/health", tags=["System Health"])


@router.get("")
def get_system_health():
    """Retrieve complete system health snapshot adapted for current input source."""
    video_fps = None
    if (
        engine.input_source_mode == "uploaded_video"
        and engine.active_input_source
        and hasattr(engine.active_input_source, "fps")
    ):
        video_fps = round(getattr(engine.active_input_source, "fps", 0.0), 1)

    status_str = "IDLE"
    if engine.is_running:
        if engine.input_source_mode == "uploaded_video":
            status_str = "PAUSED" if engine._is_paused else "PROCESSING"
        else:
            status_str = "ONLINE"
    elif engine.session_summary and engine.input_source_mode == "uploaded_video":
        status_str = "COMPLETED"

    engine_status = {
        "is_running": engine.is_running,
        "input_source": engine.input_source_mode,
        "status": status_str,
        "camera_online": engine.is_running and engine.input_source_mode == "webcam",
        "fps": round(engine.current_fps, 1),
        "processing_fps": round(engine.current_fps, 1),
        "video_fps": video_fps,
        "latency_ms": round(engine.current_latency_ms, 1),
        "frame_count": engine.frame_count,
        "session_id": engine.active_session_id,
        "models": engine.model_status,
        "video_info": engine._latest_telemetry.get("video_info"),
    }
    return health_collector.get_health_snapshot(engine_status=engine_status)
