"""
Incident Summary Generator (Stage 6)

Generates concise, factual incident summary paragraphs from event data
using a structured template. No LLM or external API required.
"""

import logging
from typing import Optional

from src.incident.event import IncidentEvent

logger = logging.getLogger(__name__)


class IncidentSummaryGenerator:
    """Generates incident summary text from event metadata."""

    def generate(self, event: IncidentEvent) -> str:
        """
        Generate a factual summary paragraph for a finalized incident event.

        The summary is built entirely from observed data — no invented information.
        """
        parts = []

        # ── Opening: what happened ───────────────────────────────────────
        labels_str = _format_labels(event.suspicious_labels)
        if getattr(event, "input_source", "webcam") == "uploaded_video":
            v_name = getattr(event, "video_filename", "video")
            parts.append(
                f"A suspicious object detection event was recorded in uploaded video '{v_name}' involving {labels_str}."
            )
        else:
            parts.append(
                f"A suspicious object detection event was recorded involving {labels_str}."
            )

        # ── Timing ───────────────────────────────────────────────────────
        duration = event.duration_seconds
        if duration >= 60:
            dur_str = f"approximately {int(duration // 60)} minute(s) and {int(duration % 60)} second(s)"
        else:
            dur_str = f"approximately {int(duration)} second(s)"

        if getattr(event, "input_source", "webcam") == "uploaded_video":
            v_start = getattr(event, "video_time_start", None) or event.start_time.strftime("%H:%M:%S")
            v_end = getattr(event, "video_time_end", None) or (event.end_time.strftime("%H:%M:%S") if event.end_time else "end")
            parts.append(
                f"The event occurred at video time {v_start} to {v_end}, lasting {dur_str}."
            )
        else:
            start_str = event.start_time.strftime("%H:%M:%S")
            end_str = event.end_time.strftime("%H:%M:%S") if event.end_time else "unknown"
            parts.append(
                f"The event started at {start_str} and ended at {end_str}, lasting {dur_str}."
            )

        # ── Confidence ───────────────────────────────────────────────────
        if event.label_confidences:
            conf_parts = []
            for label, conf in sorted(event.label_confidences.items()):
                conf_parts.append(f"{label} ({conf * 100:.1f}% confidence)")
            parts.append(
                f"The detected object(s) and their peak confidence: {'; '.join(conf_parts)}."
            )

        # ── Individuals observed ─────────────────────────────────────────
        parts.append(_format_individuals(event))

        # ── Reason ───────────────────────────────────────────────────────
        parts.append(
            "The event was flagged because the detected object belongs to the system's "
            "configured suspicious-object list."
        )

        # ── Evidence reference ───────────────────────────────────────────
        if event.video_clip_path:
            parts.append(
                "A video segment containing the relevant event footage is attached for review."
            )
        else:
            parts.append(
                "Video evidence was not successfully generated for this event."
            )

        summary = " ".join(parts)
        return summary


def _format_labels(labels: set) -> str:
    """Format a set of suspicious labels into a readable string."""
    sorted_labels = sorted(labels)
    if len(sorted_labels) == 1:
        return f"a {sorted_labels[0]}"
    elif len(sorted_labels) == 2:
        return f"{sorted_labels[0]} and {sorted_labels[1]}"
    else:
        return f"{', '.join(sorted_labels[:-1])}, and {sorted_labels[-1]}"


def _format_individuals(event: IncidentEvent) -> str:
    """Format the individuals observed during the event."""
    names = sorted(event.observed_identities - {"UNKNOWN"})
    has_unknown = event.has_unknown_person or "UNKNOWN" in event.observed_identities

    if not names and not has_unknown:
        return "No individuals were identifiable during the event."

    parts = []
    if names:
        if len(names) == 1:
            parts.append(
                f"{names[0]} was identified as an individual observed in the monitored area during the event."
            )
        else:
            names_str = ", ".join(names[:-1]) + f", and {names[-1]}"
            parts.append(
                f"{names_str} were identified as individuals observed in the monitored area during the event."
            )

    if has_unknown:
        if names:
            parts.append("An unknown individual was also present during the event.")
        else:
            parts.append(
                "An unknown individual was present in the monitored area during the event. "
                "No recognized individuals could be identified."
            )

    return " ".join(parts)
