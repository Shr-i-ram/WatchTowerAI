"""
Evidence Review Routes Module

Provides endpoints for streaming saved MP4 incident evidence videos with
HTTP 206 Partial Content (Byte-Range) support for smooth seeking in browser
players, as well as file download capabilities.
"""

import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse

from src.backend.database import db

router = APIRouter(prefix="/api/incidents", tags=["Evidence"])


def _find_evidence_path(incident_id: str) -> Path:
    """Resolve and verify existence of the incident MP4 file in browser-compatible H.264 format."""
    incident = db.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")

    video_path_str = incident.get("evidence_video_path")
    if not video_path_str:
        raise HTTPException(status_code=404, detail="No evidence video recorded for this incident.")

    p = Path(video_path_str)

    # Check if a dedicated browser-compatible H.264 version exists
    h264_p = p.with_name(f"{p.stem}_h264{p.suffix}")
    if h264_p.exists() and h264_p.stat().st_size > 0:
        return h264_p

    if not p.exists() or p.stat().st_size == 0:
        raise HTTPException(status_code=404, detail="Evidence video file is missing or empty.")

    # Ensure file is browser-compatible H.264
    from src.incident.clip_generator import ensure_browser_compatible_h264
    return ensure_browser_compatible_h264(p)


@router.get("/{incident_id}/evidence/video")
async def stream_evidence_video(incident_id: str, request: Request, range: Optional[str] = Header(None)):
    """
    Stream MP4 evidence video supporting HTTP 206 Partial Content byte ranges.
    Allows seeking, fast-forwarding, and progressive loading in HTML5 video players.
    """
    video_path = _find_evidence_path(incident_id)
    file_size = video_path.stat().st_size
    content_type = "video/mp4"

    if range:
        # Parse range header: e.g. "bytes=0-1048575" or "bytes=500000-"
        try:
            range_unit, range_spec = range.strip().split("=")
            if range_unit != "bytes":
                raise ValueError()

            start_str, end_str = range_spec.split("-")
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else file_size - 1
            if end >= file_size:
                end = file_size - 1

            chunk_size = end - start + 1

            def iter_file():
                with open(video_path, "rb") as f:
                    f.seek(start)
                    remaining = chunk_size
                    buffer_size = 64 * 1024  # 64 KB chunks
                    while remaining > 0:
                        read_bytes = min(buffer_size, remaining)
                        data = f.read(read_bytes)
                        if not data:
                            break
                        remaining -= len(data)
                        yield data

            headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_size),
                "Content-Type": content_type,
            }
            return StreamingResponse(iter_file(), status_code=206, headers=headers)
        except Exception:
            # Fallback to full file response if range parsing fails
            pass

    return FileResponse(
        str(video_path),
        media_type=content_type,
        headers={"Accept-Ranges": "bytes"},
    )


@router.get("/{incident_id}/evidence/download")
def download_evidence_video(incident_id: str):
    """Download the full evidence MP4 file as an attachment."""
    video_path = _find_evidence_path(incident_id)
    return FileResponse(
        str(video_path),
        filename=video_path.name,
        media_type="video/mp4",
        content_disposition_type="attachment",
    )
