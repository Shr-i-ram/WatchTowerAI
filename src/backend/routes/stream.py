"""
Streaming Routes Module

Provides live MJPEG video stream and single-frame snapshot endpoints for
browser consumption.
"""

import asyncio
import time
from typing import AsyncGenerator

import cv2
import numpy as np
from fastapi import APIRouter, Response
from fastapi.responses import StreamingResponse

from src.backend.engine import engine

router = APIRouter(prefix="/api/stream", tags=["Streaming"])


def _generate_placeholder_frame(text: str = "CAMERA OFFLINE") -> bytes:
    """Generate a clean dark placeholder frame with status text."""
    h, w = 720, 1280
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Dark subtle grid
    frame[:] = (18, 20, 24)

    # Status box
    box_w, box_h = 560, 140
    bx1 = (w - box_w) // 2
    by1 = (h - box_h) // 2
    cv2.rectangle(frame, (bx1, by1), (bx1 + box_w, by1 + box_h), (30, 34, 42), -1)
    cv2.rectangle(frame, (bx1, by1), (bx1 + box_w, by1 + box_h), (60, 68, 80), 1)

    # Title & subtitle
    cv2.putText(
        frame,
        text,
        (bx1 + 30, by1 + 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Press 'Start Monitoring' to begin live CCTV feed",
        (bx1 + 30, by1 + 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (130, 140, 155),
        1,
        cv2.LINE_AA,
    )

    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes()


async def mjpeg_frame_generator() -> AsyncGenerator[bytes, None]:
    """Asynchronously streams JPEG frames formatted as multipart/x-mixed-replace."""
    placeholder_jpeg = _generate_placeholder_frame()

    while True:
        frame_bytes = engine.get_latest_jpeg()
        if frame_bytes is None:
            frame_bytes = placeholder_jpeg

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
        # Yield at ~30 FPS max to avoid runaway CPU in the streaming task
        await asyncio.sleep(0.033)


@router.get("/video")
async def get_video_stream():
    """
    Live CCTV video stream in MJPEG format.
    Can be directly embedded into an HTML <img> tag:
    <img src="/api/stream/video" alt="CCTV Feed" />
    """
    return StreamingResponse(
        mjpeg_frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/snapshot")
async def get_snapshot():
    """Returns the latest single frame as JPEG."""
    frame_bytes = engine.get_latest_jpeg()
    if frame_bytes is None:
        frame_bytes = _generate_placeholder_frame()
    return Response(content=frame_bytes, media_type="image/jpeg")
