"""
Object Detection Configuration (Stage 4)

Centralized configuration for YOLOE prompt-free object detection,
suspicious-object list, and inference parameters.
"""

from typing import Set

# ── Suspicious Object Labels ───────────────────────────────────────────────
# Exact labels as returned by YOLOE-26L-Seg-PF in prompt-free mode.
# Edit this set to change what triggers an OBJECT SUSPICIOUS ALERT.
# Case-sensitive: must match the model's native label output exactly.
SUSPICIOUS_OBJECTS: Set[str] = {
    # Firearms
    "gun",
    "handgun",
    "machine gun",
    "rifle",
    "shotgun",

    # Bladed weapons
    "knife",
    "kitchen knife",
    "steak knife",
    "machete",
    "dagger",
    "sword",
    "spear",
    "razor blade",
    "blade",
    "razor",

    # General weapons / threat items
    "weapon",
    "bomb",
    "bullet",

    # Tools (potential weapons)
    "scissors",
    "shears",
    "hammer",
    "mallet",
    "handsaw",
    "saw",
    "crowbar",

    # Medical / restraint
    "syringe",
    "handcuff",

    # Fire / chemical hazards
    "fire",
    "flame",
    "explosion",
    "firecracker",
    "firework",
    "fuel",
    "smoke",
    "chemical compound",
}


def is_suspicious_object(label: str) -> bool:
    """Check if a detected object label is classified as suspicious."""
    return label in SUSPICIOUS_OBJECTS


# ── YOLOE Model Configuration ─────────────────────────────────────────────
# Model checkpoint name — ultralytics will download automatically
YOLOE_MODEL_NAME = "yoloe-26l-seg-pf.pt"

# Confidence threshold for filtering low-confidence detections
YOLOE_CONFIDENCE_THRESHOLD = 0.35

# Minimum confidence to visualize and process an object (distance/size/etc.)
# Only detections at or above this threshold are displayed and passed
# to spatial estimation. Separate from the model-level threshold above.
OBJECT_DISPLAY_CONFIDENCE_THRESHOLD = 0.60

# ── Temporal Confirmation ──────────────────────────────────────────────────
# A suspicious object must appear in at least this many of the last N
# inference frames before raising an OBJECT SUSPICIOUS ALERT.
# This reduces false positives from single-frame misdetections.
OBJECT_ALERT_CONFIRM_FRAMES = 3   # out of last N
OBJECT_ALERT_HISTORY_SIZE = 5     # sliding window size

# ── Inference Interval ─────────────────────────────────────────────────────
# Run YOLOE every N webcam frames (like the action model interval).
# Higher = more responsive but uses more GPU.
# Lower = faster overall FPS.
OBJECT_INFERENCE_INTERVAL = 6  # every N frames
