"""
Incident Email Notifier (Stage 6)

Sends incident notification emails using the Resend API.
Loads configuration from the project .env file.
Handles attachment size limits gracefully.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.incident.config import EMAIL_SUBJECT, ENV_FILE, MAX_ATTACHMENT_BYTES
from src.incident.event import IncidentEvent

logger = logging.getLogger(__name__)


def _load_env():
    """Load .env file using python-dotenv."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ENV_FILE)
    except ImportError:
        logger.warning("[EMAIL] python-dotenv not installed; reading env from os.environ only.")
    except Exception as e:
        logger.warning(f"[EMAIL] Failed to load .env: {e}")


class IncidentEmailNotifier:
    """Sends incident notification emails via Resend."""

    def __init__(self):
        _load_env()
        self.api_key = os.environ.get("RESEND_API_KEY", "")
        self.recipient = os.environ.get("INCIDENT_EMAIL_RECIPIENT", "")
        self.sender = os.environ.get("INCIDENT_EMAIL_SENDER", "")

        if not self.api_key:
            logger.warning("[EMAIL] RESEND_API_KEY not set — email delivery disabled.")
        if not self.recipient:
            logger.warning("[EMAIL] INCIDENT_EMAIL_RECIPIENT not set — email delivery disabled.")
        if not self.sender:
            logger.warning("[EMAIL] INCIDENT_EMAIL_SENDER not set — using default Resend address.")

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.recipient)

    def send_incident_email(
        self,
        event: IncidentEvent,
        summary: str,
        video_clip_path: Optional[str] = None,
    ) -> bool:
        """
        Send an incident notification email with summary and optional video attachment.

        Returns True if the email was sent successfully, False otherwise.
        """
        if not self.is_configured:
            logger.warning("[EMAIL] Cannot send — email not configured.")
            return False

        try:
            import resend
        except ImportError:
            logger.error("[EMAIL] resend package not installed. Run: pip install resend")
            return False

        try:
            resend.api_key = self.api_key
            try:
                from resend.http_client_requests import RequestsClient
                resend.default_http_client = RequestsClient(timeout=120)
            except Exception:
                pass

            # Prefer browser/web-compatible H.264 version if available
            effective_video_path = video_clip_path
            if effective_video_path:
                p = Path(effective_video_path)
                h264_p = p.with_name(f"{p.stem}_h264{p.suffix}")
                if h264_p.exists() and h264_p.stat().st_size > 0:
                    effective_video_path = str(h264_p)

            # ── Build email body ─────────────────────────────────────────
            body = self._build_email_body(event, summary)

            # ── Build email payload ──────────────────────────────────────
            payload = {
                "from": self.sender or "onboarding@resend.dev",
                "to": [self.recipient],
                "subject": EMAIL_SUBJECT,
                "text": body,
            }

            # ── Handle attachment ────────────────────────────────────────
            filename = None
            if effective_video_path and Path(effective_video_path).exists():
                clip_size = Path(effective_video_path).stat().st_size
                if clip_size <= MAX_ATTACHMENT_BYTES:
                    import base64

                    with open(effective_video_path, "rb") as f:
                        clip_b64 = base64.b64encode(f.read()).decode("utf-8")

                    filename = Path(effective_video_path).name
                    payload["attachments"] = [
                        {
                            "filename": filename,
                            "content": clip_b64,
                        }
                    ]
                    logger.info(
                        f"[EMAIL] Attaching video: {filename} ({clip_size / 1024 / 1024:.1f} MB)"
                    )
                else:
                    size_mb = clip_size / 1024 / 1024
                    limit_mb = MAX_ATTACHMENT_BYTES / 1024 / 1024
                    logger.warning(
                        f"[EMAIL] Video clip ({size_mb:.1f} MB) exceeds attachment limit "
                        f"({limit_mb:.0f} MB). Sending email without attachment."
                    )

            # ── Send via Resend with defensive fallback ──────────────────
            try:
                result = resend.Emails.send(payload)
            except Exception as send_err:
                if "attachments" in payload:
                    logger.warning(
                        f"[EMAIL] Attachment upload failed ({send_err}). "
                        f"Retrying email dispatch without attachment to ensure alert delivery..."
                    )
                    payload.pop("attachments", None)
                    payload["text"] += (
                        f"\n\n[NOTE] Video evidence ({filename}) could not be attached due to network timeout. "
                        f"The video file is securely saved on the monitoring server and available via the CCTV Dashboard."
                    )
                    try:
                        result = resend.Emails.send(payload)
                    except Exception as retry_err:
                        logger.error(f"[EMAIL] Fallback email send without attachment also failed: {retry_err}")
                        return False
                else:
                    logger.error(f"[EMAIL] Failed to send incident email: {send_err}")
                    return False

            if result and "id" in result:
                logger.info(
                    f"[EMAIL] Incident email sent successfully. "
                    f"Resend ID: {result['id']}, To: {self.recipient}"
                )
                return True
            else:
                logger.error(f"[EMAIL] Resend returned unexpected result: {result}")
                return False

        except Exception as e:
            logger.error(f"[EMAIL] Failed to send incident email: {e}")
            return False

    def _build_email_body(self, event: IncidentEvent, summary: str) -> str:
        """Build a structured plain-text email body."""
        is_video = getattr(event, "input_source", "webcam") == "uploaded_video"
        lines = [
            "=" * 60,
            "  L&T CCTV AI — SECURITY INCIDENT NOTIFICATION",
            "=" * 60,
            "",
            f"Incident ID:       {event.event_id}",
            f"Incident Type:     Suspicious Object Detection",
        ]

        if is_video:
            lines.append("Source:            Uploaded Video")
            lines.append(f"Video File:        {getattr(event, 'video_filename', 'N/A')}")
            v_start = getattr(event, "video_time_start", None) or event.start_time.strftime("%H:%M:%S")
            v_end = getattr(event, "video_time_end", None) or (event.end_time.strftime("%H:%M:%S") if event.end_time else "Ongoing")
            lines.append(f"Video Time:        {v_start} – {v_end}")
            lines.append(f"Duration:          {event.duration_seconds:.1f} seconds")
            lines.append(f"Detected Object(s): {', '.join(sorted(event.suspicious_labels))}")
            lines.append(f"Analysis Time:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            lines.append("Source:            Live Webcam")
            lines.append(f"Detected Object(s): {', '.join(sorted(event.suspicious_labels))}")
            lines.append(f"Start Time:        {event.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            lines.append(f"End Time:          {event.end_time.strftime('%Y-%m-%d %H:%M:%S') if event.end_time else 'Ongoing'}")
            lines.append(f"Duration:          {event.duration_seconds:.1f} seconds")

        lines.append("")

        # Confidence details
        if event.label_confidences:
            lines.append("Detection Confidence:")
            for label, conf in sorted(event.label_confidences.items()):
                lines.append(f"  - {label}: {conf * 100:.1f}%")
            lines.append("")

        # Individuals
        names = sorted(event.observed_identities - {"UNKNOWN"})
        has_unknown = event.has_unknown_person or "UNKNOWN" in event.observed_identities
        if names:
            lines.append(f"Individuals Observed: {', '.join(names)}")
        if has_unknown:
            lines.append("Note: An unknown individual was also present during the event.")
        if not names and not has_unknown:
            lines.append("Individuals Observed: None identifiable")
        lines.append("")

        lines.append(
            "Reason: The detected object belongs to the system's configured "
            "suspicious-object list."
        )
        lines.append("")

        if event.video_clip_path:
            lines.append(f"Video Evidence: {Path(event.video_clip_path).name}")
        lines.append("")

        lines.append("-" * 60)
        lines.append("INCIDENT SUMMARY")
        lines.append("-" * 60)
        lines.append("")
        lines.append(summary)
        lines.append("")
        lines.append("-" * 60)
        lines.append("This is an automated notification from the L&T CCTV AI Monitoring System.")
        lines.append("=" * 60)

        return "\n".join(lines)
