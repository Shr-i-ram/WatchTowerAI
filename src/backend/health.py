"""
System Health Monitoring Module

Collects real-time operational metrics for camera, inference engine, models,
hardware (CUDA GPU, CPU, RAM), and storage. Gathers metrics asynchronously
or at a low sampling rate so as not to impact live inference performance.
"""

import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import psutil

from src.backend.database import db
from src.incident.config import INCIDENTS_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)


class SystemHealthCollector:
    """Collects and caches operational health telemetry."""

    def __init__(self, cache_ttl_seconds: float = 1.0):
        self.cache_ttl = cache_ttl_seconds
        self._last_sample_time: float = 0.0
        self._cached_telemetry: Optional[Dict[str, Any]] = None

    def get_health_snapshot(
        self,
        engine_status: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Get system health metrics. Caches expensive hardware calls to avoid
        hogging resources during frame rendering.
        """
        now = time.time()
        if (
            self._cached_telemetry is not None
            and (now - self._last_sample_time) < self.cache_ttl
        ):
            # Update dynamic engine status even if hardware stats are cached
            if engine_status:
                self._cached_telemetry["engine"].update(engine_status)
            return self._cached_telemetry

        # ── Hardware Telemetry ──────────────────────────────────────────────
        gpu_info = self._get_gpu_info()
        cpu_percent = psutil.cpu_percent(interval=None)
        cpu_cores = psutil.cpu_count(logical=True)
        mem = psutil.virtual_memory()

        # ── Storage Telemetry ───────────────────────────────────────────────
        storage_info = self._get_storage_info()

        # ── Database & Email Status ─────────────────────────────────────────
        db_stats = db.get_stats()
        email_configured = bool(
            os.environ.get("RESEND_API_KEY") and os.environ.get("INCIDENT_EMAIL_RECIPIENT")
        )
        email_recipient = os.environ.get("INCIDENT_EMAIL_RECIPIENT", "")

        # ── Combined Telemetry ──────────────────────────────────────────────
        telemetry = {
            "timestamp": datetime.now().isoformat(),
            "hardware": {
                "gpu": gpu_info,
                "cpu": {
                    "usage_percent": round(cpu_percent, 1),
                    "cores": cpu_cores,
                },
                "ram": {
                    "used_gb": round((mem.total - mem.available) / (1024**3), 2),
                    "total_gb": round(mem.total / (1024**3), 2),
                    "percent": round(mem.percent, 1),
                },
            },
            "storage": storage_info,
            "subsystems": {
                "database": {
                    "status": "ONLINE",
                    "path": str(db.db_path),
                    "total_incidents": db_stats["total_incidents"],
                    "today_incidents": db_stats["today_incidents"],
                },
                "email_service": {
                    "status": "CONFIGURED" if email_configured else "LOCAL_ONLY",
                    "recipient": email_recipient if email_configured else None,
                    "provider": "Resend API",
                },
            },
            "engine": engine_status or {
                "is_running": False,
                "camera_online": False,
                "fps": 0.0,
                "latency_ms": 0.0,
                "models": {
                    "yolo_person": "NOT_LOADED",
                    "face_recognition": "NOT_LOADED",
                    "action_recognition": "NOT_LOADED",
                    "yoloe_objects": "NOT_LOADED",
                    "unidepth_spatial": "NOT_LOADED",
                },
            },
        }

        self._cached_telemetry = telemetry
        self._last_sample_time = now
        return telemetry

    def _get_gpu_info(self) -> Dict[str, Any]:
        """Fetch PyTorch CUDA GPU details without external dependencies."""
        try:
            import torch

            if torch.cuda.is_available():
                device_name = torch.cuda.get_device_name(0)
                device_count = torch.cuda.device_count()
                alloc_bytes = torch.cuda.memory_allocated(0)
                reserved_bytes = torch.cuda.memory_reserved(0)
                # Total memory via device properties
                props = torch.cuda.get_device_properties(0)
                total_bytes = getattr(props, "total_memory", 0)

                return {
                    "available": True,
                    "device_name": device_name,
                    "device_count": device_count,
                    "allocated_mb": round(alloc_bytes / (1024**2), 1),
                    "reserved_mb": round(reserved_bytes / (1024**2), 1),
                    "total_mb": round(total_bytes / (1024**2), 1) if total_bytes else None,
                    "utilization_percent": round((alloc_bytes / total_bytes * 100), 1)
                    if total_bytes
                    else None,
                    "cuda_version": torch.version.cuda or "Unknown",
                }
            else:
                return {
                    "available": False,
                    "device_name": "CPU (No CUDA)",
                    "reason": "torch.cuda.is_available() is False",
                }
        except Exception as e:
            return {
                "available": False,
                "error": str(e),
            }

    def _get_storage_info(self) -> Dict[str, Any]:
        """Check evidence storage size and available disk space."""
        try:
            incidents_dir = Path(INCIDENTS_DIR)
            incidents_dir.mkdir(parents=True, exist_ok=True)

            # Calculate folder size
            total_size_bytes = sum(
                f.stat().st_size for f in incidents_dir.glob("*") if f.is_file()
            )
            file_count = len(list(incidents_dir.glob("*.mp4")))

            # Free disk space
            disk_usage = shutil.disk_usage(str(incidents_dir))

            return {
                "status": "ONLINE",
                "evidence_dir": str(incidents_dir),
                "total_evidence_files": file_count,
                "evidence_size_mb": round(total_size_bytes / (1024**2), 2),
                "free_disk_gb": round(disk_usage.free / (1024**3), 2),
                "total_disk_gb": round(disk_usage.total / (1024**3), 2),
            }
        except Exception as e:
            return {
                "status": "DEGRADED",
                "error": str(e),
            }


# Global health collector instance
health_collector = SystemHealthCollector()
