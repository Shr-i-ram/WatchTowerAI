"""
Central Monitoring Engine Module

Orchestrates the complete multi-stage AI monitoring pipeline in a background thread:
  Stage 1: Person detection (YOLO11m) & ArcFace identity recognition
  Stage 2: Scene-level action classification (VideoMAE / r3d-18)
  Stage 3: BoT-SORT person tracking, session management & logging
  Stage 4: Prompt-free object detection (YOLOE) & suspicious object alerts
  Stage 5: Spatial metric depth & dimension estimation (UniDepth V2)
  Stage 6: Incident event lifecycle, evidence clipping, email & SQLite persistence

Maintains thread-safe live frame buffers for MJPEG browser streaming and
broadcasts structured telemetry over WebSockets.
"""

import logging
import os
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.action.config import (
    ACTION_SMOOTHING_MIN,
    ACTION_SMOOTHING_WINDOW,
    MODEL_SAVE_DIR,
    NUM_FRAMES,
    WEBCAM_ACTION_INTERVAL,
    WEBCAM_BUFFER_SIZE,
    get_status,
)
from src.action.inference import ActionRecognizer, TemporalActionState
from src.backend.database import db
from src.backend.health import health_collector
from src.camera.input_source import InputFrame, InputSource, VideoFileInput, WebcamInput, format_hhmmss
from src.camera.webcam import FPSCounter, WebcamCapture
from src.detection.person_detector import PersonDetector
from src.face.face_detector import FaceDetector
from src.face.gallery import IdentityGallery
from src.face.recognizer import FaceRecognizer
from src.incident.clip_generator import IncidentClipGenerator
from src.incident.config import INCIDENTS_DIR
from src.incident.email_notifier import IncidentEmailNotifier
from src.incident.event import IncidentEvent, IncidentManager
from src.incident.summary import IncidentSummaryGenerator
from src.incident.video_buffer import RollingVideoBuffer
from src.monitoring.config import (
    IDENTITY_REFRESH_INTERVAL,
    TRACK_MIN_CONFIDENCE,
    TRACKER_CONFIG,
)
from src.monitoring.logger import MonitoringLogger
from src.monitoring.session import PersonSession, SessionManager
from src.object_detection.alert import ObjectAlertState
from src.object_detection.config import (
    OBJECT_DISPLAY_CONFIDENCE_THRESHOLD,
    OBJECT_INFERENCE_INTERVAL,
    SUSPICIOUS_OBJECTS,
    YOLOE_CONFIDENCE_THRESHOLD,
)
from src.object_detection.detector import DetectedObject, ObjectDetector
from src.object_detection.visualization import draw_object_alert, draw_object_detections
from src.spatial.config import (
    SPATIAL_FOR_OBJECTS,
    SPATIAL_FOR_PERSONS,
    SPATIAL_INFERENCE_INTERVAL,
    UNIDEPTH_MODEL,
)
from src.spatial.depth_estimator import UniDepthEstimator
from src.spatial.size_calculator import SpatialCalculator
from src.spatial.visualization import draw_spatial_info
from src.tracking.tracker import TrackedPerson
from src.visualization.monitoring_overlay import draw_bottom_panel, render_tracked_persons

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GALLERY_DIR = PROJECT_ROOT / "models" / "face_gallery"
YOLO_MODEL = str(PROJECT_ROOT / "yolo11m.pt")
YOLO_CONFIDENCE = 0.5
YOLO_IOU = 0.45
SIMILARITY_THRESHOLD = 0.45
SMOOTHING_WINDOW = 5
SMOOTHING_MIN_FRAMES = 3
DEFAULT_CAMERA_INDEX = 0
DEFAULT_CAMERA_WIDTH = 1280
DEFAULT_CAMERA_HEIGHT = 720


class MonitoringEngine:
    """
    Central, thread-safe monitoring engine. Runs capture and multi-model
    inference in a background thread.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Engine state flags
        self.is_running = False
        self.input_source_mode: str = "webcam"
        self.active_input_source: Optional[InputSource] = None
        self.active_session_id: Optional[str] = None
        self.session_summary: Optional[Dict[str, Any]] = None

        self.camera_index = DEFAULT_CAMERA_INDEX
        self.camera_width = DEFAULT_CAMERA_WIDTH
        self.camera_height = DEFAULT_CAMERA_HEIGHT

        # Video file state & controls
        self._video_path: Optional[Path] = None
        self._video_filename: Optional[str] = None
        self._is_paused = False
        self._seek_requested_seconds: Optional[float] = None

        # Session metrics for completion summary
        self._session_incidents_count = 0
        self._session_evidence_count = 0
        self._session_emails_count = 0
        self._session_observed_objects: Set[str] = set()
        self._session_observed_identities: Set[str] = set()

        # Latency & FPS metrics
        self.current_fps = 0.0
        self.current_latency_ms = 0.0
        self.frame_count = 0
        self.start_time: Optional[float] = None

        # Model references & loaded state
        self.person_detector: Optional[PersonDetector] = None
        self.face_detector: Optional[FaceDetector] = None
        self.face_recognizer: Optional[FaceRecognizer] = None
        self.gallery: Optional[IdentityGallery] = None
        self.action_recognizer: Optional[ActionRecognizer] = None
        self.object_detector: Optional[ObjectDetector] = None
        self.depth_estimator: Optional[UniDepthEstimator] = None
        self.size_calculator: Optional[SpatialCalculator] = None

        self.model_status: Dict[str, str] = {
            "yolo_person": "NOT_LOADED",
            "face_recognition": "NOT_LOADED",
            "action_recognition": "NOT_LOADED",
            "yoloe_objects": "NOT_LOADED",
            "unidepth_spatial": "NOT_LOADED",
        }

        # Frame & Telemetry buffers (thread-safe access)
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Dict[str, Any] = self._build_empty_telemetry()

        # Event callbacks / WebSocket listeners
        self._ws_listeners: Set[Any] = set()

    def _build_empty_telemetry(self) -> Dict[str, Any]:
        """Generate a clean initial telemetry payload."""
        return {
            "timestamp": datetime.now().isoformat(),
            "monitoring_active": self.is_running,
            "input_source": getattr(self, "input_source_mode", "webcam"),
            "session_id": getattr(self, "active_session_id", None),
            "fps": 0.0,
            "latency_ms": 0.0,
            "camera": {
                "online": False,
                "index": self.camera_index,
                "resolution": f"{self.camera_width}x{self.camera_height}",
            },
            "video_info": None,
            "persons": [],
            "objects": [],
            "action": {
                "name": "Stand",
                "confidence": 0.0,
                "status": "NORMAL",
            },
            "object_status": "NORMAL",
            "active_alert": None,
            "stats": {
                "num_persons": 0,
                "active_tracks": 0,
                "frame_count": 0,
            },
        }

    def load_models(self) -> None:
        """Load all AI models once into memory."""
        with self._lock:
            # ── 1. Person Detector (YOLO) ──
            try:
                if self.person_detector is None:
                    logger.info("[ENGINE] Loading YOLO11m person detector...")
                    self.person_detector = PersonDetector(
                        model_name=YOLO_MODEL,
                        confidence_threshold=YOLO_CONFIDENCE,
                        iou_threshold=YOLO_IOU,
                    )
                    self.person_detector.load()
                    self.model_status["yolo_person"] = "READY"
            except Exception as e:
                logger.error(f"[ENGINE] Failed to load YOLO: {e}")
                self.model_status["yolo_person"] = f"ERROR: {e}"

            # ── 2. Face Detection & Recognition (SCRFD + ArcFace) ──
            try:
                if self.face_detector is None:
                    logger.info("[ENGINE] Loading face detector (SCRFD) & ArcFace...")
                    self.face_detector = FaceDetector()
                    self.face_detector.load()
                    self.face_recognizer = FaceRecognizer()
                    self.face_recognizer.load_from_shared(self.face_detector._analysis)
                    self.gallery = IdentityGallery(
                        similarity_threshold=SIMILARITY_THRESHOLD,
                        gallery_dir=str(GALLERY_DIR),
                    )
                    self.gallery.load()
                    self.model_status["face_recognition"] = "READY"
            except Exception as e:
                logger.error(f"[ENGINE] Failed to load Face pipeline: {e}")
                self.model_status["face_recognition"] = f"ERROR: {e}"

            # ── 3. Action Recognition (VideoMAE / r3d-18) ──
            try:
                if self.action_recognizer is None:
                    logger.info("[ENGINE] Loading action recognition model...")
                    self.action_recognizer = ActionRecognizer()
                    self.action_recognizer.load()
                    self.model_status["action_recognition"] = "READY"
            except Exception as e:
                logger.warning(f"[ENGINE] Action model not available: {e}")
                self.model_status["action_recognition"] = f"UNAVAILABLE ({e})"

            # ── 4. YOLOE Prompt-free Object Detection ──
            try:
                if self.object_detector is None:
                    logger.info("[ENGINE] Loading YOLOE prompt-free object detector...")
                    self.object_detector = ObjectDetector(
                        confidence_threshold=YOLOE_CONFIDENCE_THRESHOLD,
                    )
                    self.object_detector.load()
                    self.model_status["yoloe_objects"] = "READY"
            except Exception as e:
                logger.error(f"[ENGINE] Failed to load YOLOE: {e}")
                self.model_status["yoloe_objects"] = f"ERROR: {e}"

            # ── 5. UniDepth V2 Spatial Estimator ──
            try:
                if self.depth_estimator is None:
                    logger.info("[ENGINE] Loading UniDepth V2 spatial estimator...")
                    self.depth_estimator = UniDepthEstimator(model_name=UNIDEPTH_MODEL)
                    self.size_calculator = SpatialCalculator()
                    self.model_status["unidepth_spatial"] = "READY"
            except Exception as e:
                logger.warning(f"[ENGINE] UniDepth V2 not available: {e}")
                self.model_status["unidepth_spatial"] = f"UNAVAILABLE ({e})"

    def start(self, camera_index: Optional[int] = None) -> bool:
        """Alias for start_webcam to maintain full backward compatibility."""
        return self.start_webcam(camera_index=camera_index)

    def start_webcam(self, camera_index: Optional[int] = None) -> bool:
        """Start the webcam monitoring thread."""
        with self._lock:
            if self.is_running:
                logger.info("[ENGINE] Monitoring loop is already running.")
                return True

            if camera_index is not None:
                self.camera_index = camera_index

            self.input_source_mode = "webcam"
            self._video_path = None
            self._video_filename = None
            self._is_paused = False
            self._seek_requested_seconds = None
            self.session_summary = None
            self.active_session_id = f"webcam_{int(time.time())}_{uuid.uuid4().hex[:8]}"

            self._session_incidents_count = 0
            self._session_evidence_count = 0
            self._session_emails_count = 0
            self._session_observed_objects = set()
            self._session_observed_identities = set()

            self._stop_event.clear()
            self.is_running = True
            self.start_time = time.time()
            self._latest_telemetry["monitoring_active"] = True
            self._latest_telemetry["input_source"] = "webcam"
            self._latest_telemetry["session_id"] = self.active_session_id
            self._latest_telemetry["camera"]["online"] = True
            self._latest_telemetry["video_info"] = None

            self._thread = threading.Thread(
                target=self._monitoring_loop,
                name="CCTV-WebcamMonitoring-Thread",
                daemon=True,
            )
            self._thread.start()
            logger.info(f"[ENGINE] Monitoring engine started on webcam {self.camera_index} (session={self.active_session_id})")
            return True

    def start_video(self, video_path: Path, filename: Optional[str] = None) -> bool:
        """Start the uploaded video monitoring thread."""
        with self._lock:
            if self.is_running:
                logger.warning("[ENGINE] A monitoring session is already active. Stop it before starting another video.")
                return False

            self.input_source_mode = "uploaded_video"
            self._video_path = Path(video_path)
            self._video_filename = filename or self._video_path.name
            self._is_paused = False
            self._seek_requested_seconds = None
            self.session_summary = None
            self.active_session_id = f"video_{int(time.time())}_{uuid.uuid4().hex[:8]}"

            self._session_incidents_count = 0
            self._session_evidence_count = 0
            self._session_emails_count = 0
            self._session_observed_objects = set()
            self._session_observed_identities = set()

            self._stop_event.clear()
            self.is_running = True
            self.start_time = time.time()
            self._latest_telemetry["monitoring_active"] = True
            self._latest_telemetry["input_source"] = "uploaded_video"
            self._latest_telemetry["session_id"] = self.active_session_id
            self._latest_telemetry["camera"]["online"] = False
            self._latest_telemetry["video_info"] = {
                "filename": self._video_filename,
                "status": "PROCESSING",
                "duration_seconds": 0.0,
                "current_position_seconds": 0.0,
                "current_position_str": "00:00:00",
                "total_duration_str": "00:00:00",
                "progress_percent": 0.0,
                "video_fps": 0.0,
                "processing_fps": 0.0,
            }

            self._thread = threading.Thread(
                target=self._monitoring_loop,
                name="CCTV-VideoMonitoring-Thread",
                daemon=True,
            )
            self._thread.start()
            logger.info(f"[ENGINE] Video monitoring started for {self._video_filename} (session={self.active_session_id})")
            return True

    def pause(self) -> bool:
        """Pause video processing."""
        with self._lock:
            if not self.is_running or self.input_source_mode != "uploaded_video":
                return False
            self._is_paused = True
            if self.active_input_source:
                self.active_input_source.pause()
            if self._latest_telemetry.get("video_info"):
                self._latest_telemetry["video_info"]["status"] = "PAUSED"
            logger.info("[ENGINE] Video monitoring paused.")
            return True

    def resume(self) -> bool:
        """Resume video processing."""
        with self._lock:
            if not self.is_running or self.input_source_mode != "uploaded_video":
                return False
            self._is_paused = False
            if self.active_input_source:
                self.active_input_source.resume()
            if self._latest_telemetry.get("video_info"):
                self._latest_telemetry["video_info"]["status"] = "PROCESSING"
            logger.info("[ENGINE] Video monitoring resumed.")
            return True

    def seek(self, position_seconds: float) -> bool:
        """Seek video processing to position in seconds."""
        with self._lock:
            if not self.is_running or self.input_source_mode != "uploaded_video":
                return False
            self._seek_requested_seconds = max(0.0, position_seconds)
            logger.info(f"[ENGINE] Video seek requested to {position_seconds:.1f}s")
            return True

    def stop(self) -> bool:
        """Signal the monitoring thread to stop and await termination."""
        with self._lock:
            if not self.is_running:
                return True

            logger.info("[ENGINE] Stopping monitoring engine...")
            self._stop_event.set()
            self.is_running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)

        # Clear active frames
        with self._lock:
            self._latest_telemetry["monitoring_active"] = False
            self._latest_telemetry["camera"]["online"] = False
            if self._latest_telemetry.get("video_info"):
                self._latest_telemetry["video_info"]["status"] = "STOPPED"

        logger.info("[ENGINE] Monitoring engine stopped.")
        return True

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Thread-safe retrieval of the most recent annotated frame as JPEG."""
        with self._lock:
            return self._latest_jpeg

    def get_latest_telemetry(self) -> Dict[str, Any]:
        """Thread-safe retrieval of current telemetry data."""
        with self._lock:
            return dict(self._latest_telemetry)

    def register_ws_listener(self, queue_or_coro: Any) -> None:
        """Register a WebSocket client queue to receive telemetry."""
        with self._lock:
            self._ws_listeners.add(queue_or_coro)

    def unregister_ws_listener(self, queue_or_coro: Any) -> None:
        """Unregister a WebSocket client."""
        with self._lock:
            self._ws_listeners.discard(queue_or_coro)

    def _broadcast_telemetry(self, telemetry: Dict[str, Any]) -> None:
        """Dispatch telemetry to all active WebSocket listeners."""
        with self._lock:
            listeners = list(self._ws_listeners)
        for listener in listeners:
            try:
                # Listener is typically an asyncio queue or callback
                if hasattr(listener, "put_nowait"):
                    listener.put_nowait(telemetry)
            except Exception:
                pass

    def _monitoring_loop(self) -> None:
        """
        Background inference loop reproducing webcam_demo.py logic with
        WebSocket and database integration, supporting abstract input sources.
        """
        self.load_models()

        if self.input_source_mode == "uploaded_video" and self._video_path:
            input_source = VideoFileInput(
                video_path=self._video_path,
                filename=self._video_filename,
                pace_playback=True,
            )
        else:
            input_source = WebcamInput(
                camera_index=self.camera_index,
                width=self.camera_width,
                height=self.camera_height,
            )

        with self._lock:
            self.active_input_source = input_source

        if not input_source.open():
            logger.error(f"[ENGINE] Could not open input source: {input_source.source_name}")
            with self._lock:
                self.is_running = False
                self.active_input_source = None
                self._latest_telemetry["camera"]["online"] = False
                self._latest_telemetry["monitoring_active"] = False
                if self._latest_telemetry.get("video_info"):
                    self._latest_telemetry["video_info"]["status"] = "ERROR"
            return

        logger.info(f"[ENGINE] Input source opened successfully: {input_source.source_name}")

        # Initialize tracking, sessions, buffers, incident manager
        source_fps_int = max(1, round(input_source.fps))
        fps_counter = FPSCounter()
        frame_count = 0
        last_refresh: Dict[int, int] = {}
        cached_matches: Dict[int, Any] = {}

        session_mgr = SessionManager()
        monitor_log = MonitoringLogger()

        stage2_active = self.model_status.get("action_recognition") == "READY"
        action_buffer: deque = deque(maxlen=WEBCAM_BUFFER_SIZE)
        action_state = TemporalActionState()
        current_action = "Stand"
        current_action_conf = 0.0
        current_action_status = "NORMAL"

        stage4_active = self.model_status.get("yoloe_objects") == "READY"
        object_alert_state = ObjectAlertState()
        current_object_detections: List[DetectedObject] = []
        confirmed_suspicious = set()
        current_object_status = "NORMAL"

        stage5_active = self.model_status.get("unidepth_spatial") == "READY"
        cached_depth_map = None
        cached_intrinsics = None
        track_spatial_info: Dict[int, tuple] = {}
        object_spatial_info: Dict[int, tuple] = {}

        # Stage 6: Incident components
        incident_mgr = IncidentManager()
        video_buffer = RollingVideoBuffer(fps=source_fps_int)
        clip_generator = IncidentClipGenerator(fps=source_fps_int)
        summary_generator = IncidentSummaryGenerator()
        email_notifier = IncidentEmailNotifier()
        pending_incident_event: Optional[IncidentEvent] = None

        last_timestamp_dt: datetime = datetime.now()
        last_timestamp_str: str = "00:00:00"
        last_timestamp_sec: float = 0.0

        try:
            while not self._stop_event.is_set():
                if self._is_paused:
                    time.sleep(0.04)
                    continue

                if self._seek_requested_seconds is not None:
                    target_sec = self._seek_requested_seconds
                    self._seek_requested_seconds = None
                    input_source.seek(target_sec)
                    action_buffer.clear()
                    action_state = TemporalActionState()
                    object_alert_state = ObjectAlertState()
                    current_object_detections.clear()
                    confirmed_suspicious.clear()
                    last_refresh.clear()
                    cached_matches.clear()

                loop_start = time.perf_counter()

                success, in_frame = input_source.read()
                if not success or in_frame is None:
                    if input_source.is_eof:
                        logger.info(f"[ENGINE] Video source reached EOF: {input_source.source_name}")
                        break
                    time.sleep(0.01)
                    continue

                frame = in_frame.frame
                frame_count = in_frame.frame_number
                last_timestamp_dt = in_frame.timestamp_datetime
                last_timestamp_str = in_frame.timestamp_str
                last_timestamp_sec = in_frame.timestamp_seconds

                fps = fps_counter.update()
                self.frame_count = frame_count

                # ── Stage 1 + 3: Person Detection + BoT-SORT Tracking ─────
                tracked_persons: List[TrackedPerson] = []
                if self.person_detector and self.person_detector.model:
                    results = self.person_detector.model.track(
                        source=frame,
                        persist=True,
                        tracker=TRACKER_CONFIG,
                        conf=YOLO_CONFIDENCE,
                        iou=YOLO_IOU,
                        classes=[0],
                        verbose=False,
                    )
                    if results and results[0].boxes is not None:
                        boxes = results[0].boxes
                        track_ids = (
                            boxes.id.cpu().numpy().astype(int)
                            if boxes.id is not None
                            else None
                        )
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()

                        for i in range(len(xyxy)):
                            tid = int(track_ids[i]) if track_ids is not None else -1
                            tracked_persons.append(
                                TrackedPerson(
                                    bbox=xyxy[i].astype(np.int32),
                                    confidence=float(confs[i]),
                                    track_id=tid,
                                )
                            )

                visible_track_ids = {
                    p.track_id for p in tracked_persons if p.track_id >= 0
                }

                # ── Stage 1: Face Recognition per Track ID ─────────────────
                track_id_to_identity: Dict[int, str] = {}
                track_id_to_sim: Dict[int, float] = {}
                tracks_to_identify: List[TrackedPerson] = []
                track_faces: Dict[int, list] = {}

                if self.face_detector and self.gallery:
                    for person in tracked_persons:
                        tid = person.track_id
                        if tid < 0:
                            continue

                        should_refresh = (
                            tid not in last_refresh
                            or (frame_count - last_refresh[tid]) >= IDENTITY_REFRESH_INTERVAL
                            or tid not in cached_matches
                        )

                        if not should_refresh and tid in cached_matches:
                            m = cached_matches[tid]
                            track_id_to_identity[tid] = m.identity
                            track_id_to_sim[tid] = m.similarity
                            continue

                        faces_in_person = self.face_detector.detect_in_region(
                            frame, person.bbox
                        )
                        track_faces[tid] = faces_in_person

                        if not faces_in_person:
                            if tid in cached_matches:
                                m = cached_matches[tid]
                                track_id_to_identity[tid] = m.identity
                                track_id_to_sim[tid] = m.similarity
                            else:
                                track_id_to_identity[tid] = "UNKNOWN"
                                track_id_to_sim[tid] = 0.0
                            continue

                        tracks_to_identify.append(person)

                    if tracks_to_identify and self.gallery.num_embeddings > 0 and self.face_recognizer:
                        all_faces = []
                        track_tid_map = []
                        for person in tracks_to_identify:
                            tid = person.track_id
                            faces = track_faces.get(tid, [])
                            if faces:
                                all_faces.append(faces[0])
                                track_tid_map.append(tid)

                        if all_faces:
                            recognized_faces = (
                                self.face_recognizer.generate_embeddings_batch(
                                    frame, all_faces
                                )
                            )
                            for rf, tid in zip(recognized_faces, track_tid_map):
                                match_result = self.gallery.match(rf.embedding)
                                track_id_to_identity[tid] = match_result.identity
                                track_id_to_sim[tid] = match_result.similarity
                                last_refresh[tid] = frame_count
                                cached_matches[tid] = match_result

                # Update sessions
                session_mgr.update(
                    tracked_track_ids=visible_track_ids,
                    frame_num=frame_count,
                    current_scene_action=current_action if stage2_active else "Stand",
                )
                for tid in visible_track_ids:
                    identity = track_id_to_identity.get(tid, "UNKNOWN")
                    sim = track_id_to_sim.get(tid, 0.0)
                    if sim > 0:
                        session_mgr.update_identity(tid, identity, sim, frame_count)

                stale_tids = set(last_refresh.keys()) - visible_track_ids
                for tid in stale_tids:
                    last_refresh.pop(tid, None)
                    cached_matches.pop(tid, None)

                # ── Stage 2: Action Recognition ────────────────────────────
                if stage2_active and self.action_recognizer:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    action_buffer.append(frame_rgb)

                    if (
                        frame_count % WEBCAM_ACTION_INTERVAL == 0
                        and len(action_buffer) >= WEBCAM_BUFFER_SIZE
                    ):
                        frames_arr = np.stack(list(action_buffer), axis=0)
                        try:
                            pred = self.action_recognizer.predict_video_tensor(frames_arr)
                            pred_action = pred.action
                            if pred_action in ("LyingDown", "Lying Down", "lying_down"):
                                pred_action = "Sit"
                            current_action, current_action_conf = action_state.update(
                                pred_action, pred.confidence
                            )
                            if current_action in ("LyingDown", "Lying Down", "lying_down"):
                                current_action = "Sit"
                            current_action_status = get_status(current_action)
                        except Exception as e:
                            logger.warning(f"[ENGINE] Action prediction failed: {e}")

                # ── Stage 4: Prompt-Free Object Detection (YOLOE) ───────────
                confirmed_suspicious: Set[str] = set()
                if stage4_active and self.object_detector and (frame_count % OBJECT_INFERENCE_INTERVAL == 2):
                    try:
                        current_object_detections = self.object_detector.detect(frame)
                        current_object_detections = [
                            det
                            for det in current_object_detections
                            if det.confidence >= OBJECT_DISPLAY_CONFIDENCE_THRESHOLD
                        ]

                        round_suspicious = {
                            det.label
                            for det in current_object_detections
                            if det.is_suspicious
                        }
                        confirmed_suspicious = object_alert_state.update(round_suspicious)

                        if confirmed_suspicious:
                            current_object_status = "SUSPICIOUS"
                        else:
                            current_object_status = "NORMAL"

                        # Stage 6 Incident integration
                        label_confs = {}
                        for det in current_object_detections:
                            if det.is_suspicious and det.label in confirmed_suspicious:
                                label_confs[det.label] = det.confidence

                        observed_ids = set()
                        has_unknown = False
                        for person in tracked_persons:
                            tid = person.track_id
                            identity = track_id_to_identity.get(tid, "UNKNOWN")
                            if identity != "UNKNOWN":
                                observed_ids.add(identity)
                            else:
                                has_unknown = True

                        finalized_event = incident_mgr.update(
                            confirmed_suspicious_labels=confirmed_suspicious,
                            frame_num=frame_count,
                            label_confidences=label_confs if label_confs else None,
                            observed_identities=observed_ids if observed_ids else None,
                            has_unknown_person=has_unknown,
                            current_time=last_timestamp_dt,
                            video_time_str=last_timestamp_str,
                            video_time_seconds=last_timestamp_sec,
                            input_source=input_source.source_type,
                            video_filename=input_source.source_name if input_source.source_type == "uploaded_video" else None,
                            session_id=self.active_session_id,
                            source_fps=input_source.fps,
                        )

                        if incident_mgr.is_event_active and not video_buffer.is_recording:
                            video_buffer.start_event()

                        if finalized_event is not None:
                            pending_incident_event = finalized_event
                            video_buffer.begin_post_event()

                    except Exception as e:
                        logger.warning(f"[ENGINE] Object detection error: {e}")
                elif stage4_active:
                    confirmed_suspicious = object_alert_state.confirmed_suspicious

                # ── Stage 5: UniDepth V2 Spatial Estimation ────────────────
                if stage5_active and self.depth_estimator and self.size_calculator and (frame_count % SPATIAL_INFERENCE_INTERVAL == 4):
                    try:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        depth_result = self.depth_estimator.predict(frame_rgb)
                        cached_depth_map = depth_result["depth"]
                        cached_intrinsics = depth_result["intrinsics"]

                        track_spatial_info.clear()
                        if SPATIAL_FOR_PERSONS:
                            for person in tracked_persons:
                                tid = person.track_id
                                if tid < 0:
                                    continue
                                dist = self.depth_estimator.get_distance_in_region(
                                    cached_depth_map, person.bbox
                                )
                                if dist is not None and cached_intrinsics is not None:
                                    size = self.size_calculator.estimate_size(
                                        person.bbox, dist, cached_intrinsics
                                    )
                                    track_spatial_info[tid] = (dist, size)

                        object_spatial_info.clear()
                        if SPATIAL_FOR_OBJECTS and current_object_detections:
                            for idx, det in enumerate(current_object_detections):
                                bbox_int = (
                                    int(det.bbox[0]),
                                    int(det.bbox[1]),
                                    int(det.bbox[2]),
                                    int(det.bbox[3]),
                                )
                                mask_np = None
                                if det.mask is not None and hasattr(det.mask, "cpu"):
                                    mask_np = det.mask.cpu().numpy().astype(bool)
                                dist = self.depth_estimator.get_distance_in_region(
                                    cached_depth_map, bbox_int, mask=mask_np
                                )
                                if dist is not None and cached_intrinsics is not None:
                                    size = self.size_calculator.estimate_size(
                                        bbox_int, dist, cached_intrinsics
                                    )
                                    object_spatial_info[idx] = (dist, size)
                    except Exception as e:
                        logger.warning(f"[ENGINE] Spatial estimation error: {e}")

                # ── Render Overlays ─────────────────────────────────────────
                annotated = render_tracked_persons(
                    frame=frame,
                    tracked_persons=tracked_persons,
                    track_id_to_identity=track_id_to_identity,
                    track_id_to_sim=track_id_to_sim,
                )

                if stage4_active and current_object_detections:
                    annotated = draw_object_detections(annotated, current_object_detections)

                if stage4_active and confirmed_suspicious:
                    annotated = draw_object_alert(annotated, confirmed_suspicious)

                if stage5_active and cached_depth_map is not None:
                    for person in tracked_persons:
                        tid = person.track_id
                        if tid in track_spatial_info:
                            dist, size = track_spatial_info[tid]
                            annotated = draw_spatial_info(
                                annotated, person.bbox, distance=dist, size=size, below_box=False
                            )

                    if current_object_detections:
                        for idx, det in enumerate(current_object_detections):
                            if idx in object_spatial_info:
                                dist, size = object_spatial_info[idx]
                                bbox_int = (
                                    int(det.bbox[0]),
                                    int(det.bbox[1]),
                                    int(det.bbox[2]),
                                    int(det.bbox[3]),
                                )
                                annotated = draw_spatial_info(
                                    annotated, bbox_int, distance=dist, size=size, below_box=True
                                )

                annotated = draw_bottom_panel(
                    annotated,
                    action=current_action if stage2_active else "---",
                    confidence=current_action_conf if stage2_active else 0.0,
                    action_status=current_action_status if stage2_active else "NORMAL",
                    object_status=current_object_status if stage4_active else "NORMAL",
                    fps=fps,
                    num_persons=len(tracked_persons),
                    num_active_sessions=session_mgr.active_count,
                )

                # Top-right video position HUD if in uploaded-video mode
                if input_source.source_type == "uploaded_video":
                    total_dur_str = format_hhmmss(input_source.duration_seconds or 0.0)
                    time_badge_text = f"VIDEO: {last_timestamp_str} / {total_dur_str}"
                    (tw_b, th_b), _ = cv2.getTextSize(time_badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                    bx = frame.shape[1] - tw_b - 20
                    by = 10
                    cv2.rectangle(annotated, (bx, by), (bx + tw_b + 12, by + th_b + 12), (0, 0, 0), -1)
                    cv2.rectangle(annotated, (bx, by), (bx + tw_b + 12, by + th_b + 12), (56, 189, 248), 1)
                    cv2.putText(
                        annotated, time_badge_text, (bx + 6, by + th_b + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 1, cv2.LINE_AA,
                    )

                # ── Buffer Management & Incident Finalization ──────────────
                video_buffer.push(annotated, timestamp=last_timestamp_sec)
                if video_buffer.is_recording:
                    video_buffer.push_event_frame(annotated, timestamp=last_timestamp_sec)

                if video_buffer.is_post_event_complete:
                    recording = video_buffer.finalize_event()
                    evt_to_process = pending_incident_event or (
                        incident_mgr.completed_events[-1]
                        if incident_mgr.completed_events
                        else None
                    )
                    if recording is not None and evt_to_process is not None:
                        self._handle_finalized_incident(
                            event=evt_to_process,
                            recording=recording,
                            clip_generator=clip_generator,
                            summary_generator=summary_generator,
                            email_notifier=email_notifier,
                            incident_mgr=incident_mgr,
                            current_action=current_action if stage2_active else "Stand",
                        )
                        pending_incident_event = None

                # ── Compress JPEG for MJPEG stream ──────────────────────────
                encode_success, jpeg_buf = cv2.imencode(
                    ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                if encode_success:
                    with self._lock:
                        self._latest_frame = annotated
                        self._latest_jpeg = jpeg_buf.tobytes()

                # ── Construct Structured Live Telemetry ─────────────────────
                try:
                    loop_end = time.perf_counter()
                    latency_ms = (loop_end - loop_start) * 1000.0
                    self.current_fps = fps
                    self.current_latency_ms = latency_ms

                    # Formulate structured detections for frontend
                    persons_payload = []
                    for p in tracked_persons:
                        tid = p.track_id
                        dist, size = track_spatial_info.get(tid, (None, None))
                        w_m, h_m = None, None
                        if size is not None:
                            if isinstance(size, (tuple, list)) and len(size) >= 2:
                                w_m = round(float(size[0]), 2)
                                h_m = round(float(size[1]), 2)
                            elif hasattr(size, "width") and hasattr(size, "height"):
                                w_m = round(float(size.width), 2)
                                h_m = round(float(size.height), 2)

                        persons_payload.append(
                            {
                                "track_id": tid,
                                "identity": track_id_to_identity.get(tid, "UNKNOWN"),
                                "similarity": round(track_id_to_sim.get(tid, 0.0), 3),
                                "confidence": round(p.confidence, 3),
                                "bbox": p.bbox.tolist() if hasattr(p.bbox, "tolist") else list(p.bbox),
                                "distance_m": round(dist, 2) if dist is not None else None,
                                "width_m": w_m,
                                "height_m": h_m,
                            }
                        )

                    objects_payload = []
                    if stage4_active and current_object_detections:
                        for idx, det in enumerate(current_object_detections):
                            dist, size = object_spatial_info.get(idx, (None, None))
                            w_m, h_m = None, None
                            if size is not None:
                                if isinstance(size, (tuple, list)) and len(size) >= 2:
                                    w_m = round(float(size[0]), 2)
                                    h_m = round(float(size[1]), 2)
                                elif hasattr(size, "width") and hasattr(size, "height"):
                                    w_m = round(float(size.width), 2)
                                    h_m = round(float(size.height), 2)

                            objects_payload.append(
                                {
                                    "label": det.label,
                                    "confidence": round(det.confidence, 3),
                                    "is_suspicious": det.is_suspicious,
                                    "bbox": [float(c) for c in det.bbox],
                                    "distance_m": round(dist, 2) if dist is not None else None,
                                    "width_m": w_m,
                                    "height_m": h_m,
                                }
                            )

                    active_alert_payload = None
                    if stage4_active and confirmed_suspicious:
                        active_alert_payload = {
                            "alert": "OBJECT SUSPICION ALERT",
                            "labels": sorted(list(confirmed_suspicious)),
                            "status": "ACTIVE",
                        }
                        if incident_mgr.active_event:
                            active_alert_payload["event_id"] = incident_mgr.active_event.event_id
                            if input_source.source_type == "uploaded_video":
                                start_sec = getattr(incident_mgr.active_event, "_start_video_seconds", 0.0) or 0.0
                                active_alert_payload["duration_seconds"] = round(max(0.0, last_timestamp_sec - start_sec), 1)
                            else:
                                active_alert_payload["duration_seconds"] = round(
                                    (datetime.now() - incident_mgr.active_event.start_time).total_seconds(),
                                    1,
                                )

                    video_info_payload = None
                    if input_source.source_type == "uploaded_video":
                        total_sec = input_source.duration_seconds or 0.0
                        prog_pct = round((last_timestamp_sec / total_sec * 100), 1) if total_sec > 0 else 0.0
                        video_info_payload = {
                            "filename": input_source.source_name,
                            "status": "PAUSED" if self._is_paused else "PROCESSING",
                            "duration_seconds": round(total_sec, 1),
                            "current_position_seconds": round(last_timestamp_sec, 1),
                            "current_position_str": last_timestamp_str,
                            "total_duration_str": format_hhmmss(total_sec),
                            "progress_percent": min(100.0, max(0.0, prog_pct)),
                            "video_fps": round(input_source.fps, 1),
                            "processing_fps": round(fps, 1),
                            "total_frames": input_source.total_frames or 0,
                            "current_frame": frame_count,
                        }

                    telemetry = {
                        "timestamp": last_timestamp_dt.isoformat() if input_source.source_type == "uploaded_video" else datetime.now().isoformat(),
                        "monitoring_active": True,
                        "input_source": input_source.source_type,
                        "session_id": self.active_session_id,
                        "fps": round(fps, 1),
                        "latency_ms": round(latency_ms, 1),
                        "camera": {
                            "online": input_source.source_type == "webcam",
                            "index": self.camera_index,
                            "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                        },
                        "video_info": video_info_payload,
                        "persons": persons_payload,
                        "objects": objects_payload,
                        "action": {
                            "name": current_action if stage2_active else "---",
                            "confidence": round(current_action_conf, 3) if stage2_active else 0.0,
                            "status": current_action_status if stage2_active else "NORMAL",
                        },
                        "object_status": current_object_status if stage4_active else "NORMAL",
                        "active_alert": active_alert_payload,
                        "stats": {
                            "num_persons": len(tracked_persons),
                            "active_tracks": session_mgr.active_count,
                            "frame_count": frame_count,
                        },
                    }

                    with self._lock:
                        self._latest_telemetry = telemetry

                    # Push telemetry to connected WebSocket clients
                    self._broadcast_telemetry(telemetry)
                except Exception as tel_err:
                    logger.warning(f"[ENGINE] Telemetry dispatch error: {tel_err}", exc_info=True)

        except Exception as e:
            logger.error(f"[ENGINE] Fatal error in monitoring loop: {e}", exc_info=True)

        finally:
            logger.info("[ENGINE] Finalizing monitoring sessions and releasing input source...")
            active = list(session_mgr.active_sessions.values())
            monitor_log.finalize(active)
            session_mgr.finalize_all()
            if session_mgr.completed_sessions:
                monitor_log.save_sessions_bulk(session_mgr.completed_sessions)

            finalized = incident_mgr.finalize_active(
                current_time=last_timestamp_dt,
                video_time_str=last_timestamp_str,
                video_time_seconds=last_timestamp_sec,
            )
            evt_to_process = finalized or pending_incident_event
            if evt_to_process is not None and evt_to_process.report_path is None:
                recording = video_buffer.finalize_event()
                if recording is not None:
                    self._handle_finalized_incident(
                        event=evt_to_process,
                        recording=recording,
                        clip_generator=clip_generator,
                        summary_generator=summary_generator,
                        email_notifier=email_notifier,
                        incident_mgr=incident_mgr,
                        current_action=current_action if stage2_active else "Stand",
                    )

            is_video_eof = input_source.source_type == "uploaded_video" and input_source.is_eof
            if is_video_eof:
                total_duration = format_hhmmss(input_source.duration_seconds or 0.0)
                summary_data = {
                    "filename": input_source.source_name,
                    "session_id": self.active_session_id,
                    "duration": total_duration,
                    "duration_seconds": input_source.duration_seconds or 0.0,
                    "incidents_count": self._session_incidents_count,
                    "evidence_count": self._session_evidence_count,
                    "emails_sent": self._session_emails_count,
                    "suspicious_objects": sorted(list(self._session_observed_objects)),
                    "observed_people": sorted(list(self._session_observed_identities - {"UNKNOWN"})),
                    "completed_at": datetime.now().isoformat(),
                }
                self.session_summary = summary_data
                self._broadcast_telemetry({
                    "type": "VIDEO_COMPLETED",
                    "summary": summary_data,
                })
                logger.info(f"[ENGINE] Video session completed: {summary_data}")

            input_source.close()
            with self._lock:
                self.is_running = False
                self.active_input_source = None
                self._latest_telemetry["monitoring_active"] = False
                self._latest_telemetry["camera"]["online"] = False
                if self._latest_telemetry.get("video_info"):
                    self._latest_telemetry["video_info"]["status"] = "COMPLETED" if is_video_eof else "STOPPED"

    def _handle_finalized_incident(
        self,
        event: IncidentEvent,
        recording: Any,
        clip_generator: IncidentClipGenerator,
        summary_generator: IncidentSummaryGenerator,
        email_notifier: IncidentEmailNotifier,
        incident_mgr: IncidentManager,
        current_action: str,
    ) -> None:
        """
        Process a completed incident event:
        1. Save MP4 video clip
        2. Generate summary
        3. Save JSON report locally
        4. Save to SQLite database
        5. Dispatch notification email
        """
        try:
            video_path = clip_generator.generate(event.event_id, recording)
            event.video_clip_path = video_path

            summary = summary_generator.generate(event)
            event.summary_text = summary

            # Save local JSON report
            incident_mgr.save_event_report(event, INCIDENTS_DIR)

            # Construct factual reason statement
            objs = ", ".join(sorted(event.suspicious_labels))
            reason_text = (
                f"The incident was created because the object detection pipeline identified {objs} "
                f"and the detection remained confirmed for the configured temporal confirmation period."
            )

            # Persist to SQLite Database immediately
            initial_email_status = "PENDING" if email_notifier.is_configured else "LOCAL_ONLY"
            db.insert_incident(
                incident_id=event.event_id,
                start_time=event.start_time.isoformat(),
                end_time=event.end_time.isoformat() if event.end_time else None,
                duration_seconds=event.duration_seconds,
                suspicious_objects=list(event.suspicious_labels),
                object_confidences=event.label_confidences,
                recognized_people=list(event.observed_identities),
                has_unknown_person=event.has_unknown_person,
                action_at_event=current_action,
                reason=reason_text,
                evidence_video_path=video_path,
                report_path=event.report_path,
                summary_text=summary,
                email_status=initial_email_status,
                status="CONFIRMED",
                camera_id="CAM-01" if getattr(event, "input_source", "webcam") == "webcam" else "VIDEO-FILE",
                input_source=getattr(event, "input_source", "webcam"),
                video_filename=getattr(event, "video_filename", None),
                video_time_start=getattr(event, "video_time_start", None),
                video_time_end=getattr(event, "video_time_end", None),
                video_duration=getattr(event, "video_duration", None),
                session_id=getattr(event, "session_id", None),
            )
            self._session_incidents_count += 1
            if video_path:
                self._session_evidence_count += 1
            self._session_observed_objects.update(event.suspicious_labels)
            self._session_observed_identities.update(event.observed_identities)

            logger.info(f"[ENGINE] Finalized incident {event.event_id} committed to database.")

            # Broadcast incident event to WS listeners immediately
            self._broadcast_telemetry(
                {
                    "type": "INCIDENT_FINALIZED",
                    "incident_id": event.event_id,
                    "objects": list(event.suspicious_labels),
                    "duration": event.duration_seconds,
                    "evidence_path": video_path,
                    "input_source": getattr(event, "input_source", "webcam"),
                    "video_time_start": getattr(event, "video_time_start", None),
                    "video_time_end": getattr(event, "video_time_end", None),
                }
            )

            # Dispatch notification email in background thread to avoid blocking inference loop
            if email_notifier.is_configured:
                def _dispatch_email():
                    try:
                        success = email_notifier.send_incident_email(event, summary, video_path)
                        final_status = "SENT" if success else "FAILED"
                        db.update_incident_email_status(event.event_id, final_status)
                        if success:
                            self._session_emails_count += 1
                        logger.info(f"[ENGINE] Incident {event.event_id} email status updated to {final_status}.")
                    except Exception as email_err:
                        logger.error(f"[ENGINE] Background email dispatch failed: {email_err}")
                        db.update_incident_email_status(event.event_id, "FAILED")

                threading.Thread(
                    target=_dispatch_email,
                    name=f"EmailDispatch-{event.event_id}",
                    daemon=True,
                ).start()
            else:
                logger.info("[ENGINE] Email not configured — report saved locally only.")

        except Exception as e:
            logger.error(f"[ENGINE] Failed to process finalized event {event.event_id}: {e}")


# Global monitoring engine singleton
engine = MonitoringEngine()
