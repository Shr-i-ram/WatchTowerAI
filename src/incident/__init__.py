"""
Incident Reporting Module — Suspicious object event capture, evidence & email notification.

Provides event-driven incident management for confirmed suspicious-object detections,
including rolling video buffers, clip generation, summary generation, and Resend email delivery.
"""

from .event import IncidentEvent, IncidentManager
from .video_buffer import RollingVideoBuffer
from .clip_generator import IncidentClipGenerator
from .summary import IncidentSummaryGenerator
from .email_notifier import IncidentEmailNotifier

__all__ = [
    "IncidentEvent",
    "IncidentManager",
    "RollingVideoBuffer",
    "IncidentClipGenerator",
    "IncidentSummaryGenerator",
    "IncidentEmailNotifier",
]
