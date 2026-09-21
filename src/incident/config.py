"""
Incident Reporting Configuration (Stage 6)

All configurable parameters for suspicious-object incident reporting,
video evidence capture, and email notification are centralized here.
"""

from pathlib import Path

# ── Project paths ───────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INCIDENTS_DIR = PROJECT_ROOT / "incidents"

# ── Rolling Video Buffer ────────────────────────────────────────────────────
# How many seconds of footage to keep in the rolling buffer at all times.
VIDEO_BUFFER_SECONDS = 15

# Frames-per-second assumption for the webcam (used to convert seconds → frames).
VIDEO_FPS = 30

# ── Event Grace Period ──────────────────────────────────────────────────────
# After the last confirmed suspicious-object detection, how many seconds to
# keep recording before finalizing the event.
EVENT_GRACE_PERIOD_SECONDS = 5

# ── Pre/Post Event Padding ──────────────────────────────────────────────────
# Extra seconds of footage to include before event start and after event end
# in the final incident clip (on top of the rolling buffer).
PRE_EVENT_PADDING_SECONDS = 3
POST_EVENT_PADDING_SECONDS = 3

# ── Incident Clip ───────────────────────────────────────────────────────────
# Codec and encoding settings for the incident MP4 clip.
CLIP_CODEC = "mp4v"
CLIP_FILE_EXTENSION = ".mp4"

# Maximum attachment size in bytes (Resend limit ~4.5 MB for email attachments).
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 4 MB

# ── Email ───────────────────────────────────────────────────────────────────
# .env file location (project root).
ENV_FILE = PROJECT_ROOT / ".env"

# Email subject line for incident notifications.
EMAIL_SUBJECT = "Security Alert: Suspicious Object Detected"
