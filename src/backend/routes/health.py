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
    """Retrieve complete system health snapshot."""
    engine_status = {
        "is_running": engine.is_running,
        "camera_online": engine.is_running,
        "fps": round(engine.current_fps, 1),
        "latency_ms": round(engine.current_latency_ms, 1),
        "frame_count": engine.frame_count,
        "models": engine.model_status,
    }
    return health_collector.get_health_snapshot(engine_status=engine_status)
