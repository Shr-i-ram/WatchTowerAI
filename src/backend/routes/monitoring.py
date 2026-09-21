"""
Monitoring Control Routes Module

Provides control endpoints to start, stop, and inspect the central monitoring engine.
"""

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel

from src.backend.engine import engine

router = APIRouter(prefix="/api/monitoring", tags=["Monitoring Control"])


class StartMonitoringRequest(BaseModel):
    camera_index: Optional[int] = None


@router.get("/status")
def get_monitoring_status():
    """Get current monitoring engine status and live telemetry."""
    return {
        "is_running": engine.is_running,
        "camera_index": engine.camera_index,
        "fps": round(engine.current_fps, 1),
        "latency_ms": round(engine.current_latency_ms, 1),
        "frame_count": engine.frame_count,
        "telemetry": engine.get_latest_telemetry(),
        "models": engine.model_status,
    }


@router.post("/start")
def start_monitoring(body: Optional[StartMonitoringRequest] = None):
    """Start the central CCTV capture and inference pipeline."""
    idx = body.camera_index if body else None
    success = engine.start(camera_index=idx)
    return {
        "success": success,
        "is_running": engine.is_running,
        "camera_index": engine.camera_index,
    }


@router.post("/stop")
def stop_monitoring():
    """Stop the CCTV capture and inference pipeline."""
    success = engine.stop()
    return {
        "success": success,
        "is_running": engine.is_running,
    }
