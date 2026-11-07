"""
Comprehensive Test Suite for Uploaded Video Input Mode & Monitoring Pipeline

Tests:
1. InputSource abstraction (WebcamInput & VideoFileInput)
2. Database schema migrations & filtering by input source
3. Video timestamp incident lifecycle & narrative summary
4. Email formatting with video timeline
5. FastAPI endpoints (upload-video, status, health, incidents)
"""

import os
import shutil
import tempfile
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.backend.app import app
from src.backend.database import db
from src.camera.input_source import InputFrame, VideoFileInput, WebcamInput
from src.incident.email_notifier import IncidentEmailNotifier
from src.incident.event import IncidentEvent, IncidentManager
from src.incident.summary import IncidentSummaryGenerator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VIDEO = PROJECT_ROOT / "archive" / "Videos" / "Videos" / "walk" / "UCFCRIME_Abuse007_walk_1.mp4"


from datetime import datetime

def test_video_file_input():
    """Test VideoFileInput reading, pacing, timestamping, seeking, and pause."""
    assert SAMPLE_VIDEO.exists(), f"Sample video not found at {SAMPLE_VIDEO}"

    source = VideoFileInput(SAMPLE_VIDEO, pace_playback=False)
    assert source.open(), "Failed to open sample video"
    assert source.fps > 0, f"Invalid FPS: {source.fps}"
    assert source.duration_seconds > 0, f"Invalid duration: {source.duration_seconds}"
    assert source.resolution[0] > 0 and source.resolution[1] > 0

    # Read first 5 frames
    frames = []
    for _ in range(5):
        ret, frame = source.read()
        assert ret and frame is not None
        assert isinstance(frame, InputFrame)
        assert frame.frame is not None
        assert not frame.is_live
        assert frame.timestamp_seconds >= 0.0
        assert ":" in frame.timestamp_str
        frames.append(frame)

    assert frames[-1].frame_number == 5

    # Test seek
    target_sec = min(1.0, source.duration_seconds / 2)
    seek_ok = source.seek(target_sec)
    assert seek_ok
    ret_seek, seek_frame = source.read()
    assert ret_seek and seek_frame is not None
    assert abs(seek_frame.timestamp_seconds - target_sec) < 0.2

    # Test pause & resume
    source.pause()
    assert source.is_paused
    source.resume()
    assert not source.is_paused

    source.close()


def test_database_schema_and_video_incidents():
    """Test SQLite schema migration and input source query filtering."""
    # Insert a test uploaded video incident
    test_id = f"test_vid_{int(time.time())}"
    success = db.insert_incident(
        incident_id=test_id,
        start_time="2026-09-23T10:00:00",
        end_time="2026-09-23T10:00:15",
        duration_seconds=15.0,
        suspicious_objects=["knife"],
        object_confidences={"knife": 0.88},
        recognized_people=["Shriram"],
        has_unknown_person=False,
        action_at_event="Walking",
        reason="Suspicious object detected and confirmed for 15 seconds.",
        summary_text="Automated summary for test incident.",
        evidence_video_path="incidents/test_clip.mp4",
        status="CONFIRMED",
        email_status="SENT",
        input_source="uploaded_video",
        video_filename="office_security.mp4",
        video_time_start="00:03:42",
        video_time_end="00:03:57",
        video_duration=15.0,
        session_id="test_session_123",
    )
    assert success, "Failed to insert uploaded video incident"

    # Fetch incident by ID
    record = db.get_incident(test_id)
    assert record is not None
    assert record["input_source"] == "uploaded_video"
    assert record["video_filename"] == "office_security.mp4"
    assert record["video_time_start"] == "00:03:42"
    assert record["video_time_end"] == "00:03:57"
    assert record["session_id"] == "test_session_123"

    # Test filtering by input_source='uploaded_video'
    results, total = db.get_incidents(input_source_filter="uploaded_video")
    assert total >= 1
    assert any(r["incident_id"] == test_id for r in results)

    # Test filtering by input_source='webcam'
    webcam_results, _ = db.get_incidents(input_source_filter="webcam")
    assert not any(r["incident_id"] == test_id for r in webcam_results)


def test_incident_event_lifecycle_video_timestamps():
    """Test that IncidentEvent correctly tracks and finalizes video playback timestamps."""
    event = IncidentEvent(
        event_id="test_event_video_001",
        start_time=datetime.fromisoformat("2026-09-23T12:00:00"),
        input_source="uploaded_video",
        video_filename="security_cam.mp4",
        video_time_start="00:02:15",
        session_id="session_xyz",
    )
    event._start_video_seconds = 135.0

    # Finalize event
    event.finalize(
        end_time=datetime.fromisoformat("2026-09-23T12:00:20"),
        video_time_str="00:02:30",
        video_time_seconds=150.0,
    )

    assert not event.is_active
    assert event.video_time_start == "00:02:15"
    assert event.video_time_end == "00:02:30"
    assert event.duration_seconds == 15.0  # 150 - 135
    assert event.video_duration == 15.0
    assert event.video_filename == "security_cam.mp4"


def test_summary_and_email_with_video_metadata():
    """Verify narrative summary and email generator format video source details accurately."""
    event = IncidentEvent(
        event_id="test_summary_001",
        start_time=datetime.fromisoformat("2026-09-23T15:30:00"),
        input_source="uploaded_video",
        video_filename="corridor_feed.mp4",
        video_time_start="00:04:10",
        session_id="sess_abc",
    )
    event._start_video_seconds = 250.0
    event.observed_identities.add("Shriram")
    event.suspicious_labels.add("knife")
    event.label_confidences["knife"] = 0.91

    event.finalize(
        end_time=datetime.fromisoformat("2026-09-23T15:30:12"),
        video_time_str="00:04:22",
        video_time_seconds=262.0,
    )

    # Test summary generator
    summary_gen = IncidentSummaryGenerator()
    summary = summary_gen.generate(event)
    assert "corridor_feed.mp4" in summary
    assert "00:04:10 to 00:04:22" in summary
    assert "knife" in summary.lower()

    # Test email notification body formatting
    notifier = IncidentEmailNotifier()
    body_text = notifier._build_email_body(event, summary)
    assert "Uploaded Video" in body_text
    assert "corridor_feed.mp4" in body_text
    assert "00:04:10" in body_text
    assert "00:04:22" in body_text
    assert "12.0 seconds" in body_text
    assert "Analysis Time:" in body_text


def test_fastapi_video_upload_and_status():
    """Test /api/monitoring/upload-video and /api/monitoring/status endpoints with TestClient."""
    client = TestClient(app)

    # 1. Test invalid file extension
    fake_txt = ("test.txt", b"hello world", "text/plain")
    res_bad = client.post("/api/monitoring/upload-video", files={"file": fake_txt})
    assert res_bad.status_code == 400
    assert "Unsupported video format" in res_bad.json()["detail"]

    # 2. Test corrupted video
    fake_mp4 = ("corrupt.mp4", b"not a valid video stream content", "video/mp4")
    res_corrupt = client.post("/api/monitoring/upload-video", files={"file": fake_mp4})
    assert res_corrupt.status_code == 400
    assert "Unable to process this video" in res_corrupt.json()["detail"]

    # 3. Test valid video upload
    with open(SAMPLE_VIDEO, "rb") as f:
        video_bytes = f.read()

    res_valid = client.post(
        "/api/monitoring/upload-video",
        files={"file": (SAMPLE_VIDEO.name, video_bytes, "video/mp4")},
    )
    assert res_valid.status_code == 200
    data = res_valid.json()
    assert data["success"]
    assert "video_id" in data
    assert data["filename"] == SAMPLE_VIDEO.name
    assert data["fps"] > 0
    assert data["frame_count"] > 0
    assert data["duration_seconds"] > 0
    assert "x" in data["resolution"]

    # 4. Test monitoring status endpoint
    res_status = client.get("/api/monitoring/status")
    assert res_status.status_code == 200
    status_data = res_status.json()
    assert "is_running" in status_data
    assert "input_source" in status_data
    assert "models" in status_data

    # 5. Test health endpoint
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    health_data = res_health.json()
    assert "hardware" in health_data
    assert "engine" in health_data

    # 6. Test incidents endpoint with input_source filter
    res_incidents = client.get("/api/incidents?input_source=uploaded_video")
    assert res_incidents.status_code == 200
    inc_data = res_incidents.json()
    assert "items" in inc_data
    assert "total" in inc_data


if __name__ == "__main__":
    tests = [
        ("Input Source Abstraction", test_video_file_input),
        ("Database Schema & Incident Filtering", test_database_schema_and_video_incidents),
        ("Incident Event Video Timestamps", test_incident_event_lifecycle_video_timestamps),
        ("Summary & Email Metadata", test_summary_and_email_with_video_metadata),
        ("FastAPI Upload & Health Endpoints", test_fastapi_video_upload_and_status),
    ]

    print("=" * 60)
    print("RUNNING UPLOADED VIDEO PIPELINE TEST SUITE")
    print("=" * 60)
    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            print(f"[RUNNING] {name}...", end=" ", flush=True)
            test_fn()
            print("PASSED")
            passed += 1
        except Exception as e:
            print(f"FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("=" * 60)
    print(f"TOTAL: {passed + failed} | PASSED: {passed} | FAILED: {failed}")
    print("=" * 60)
    if failed > 0:
        exit(1)
