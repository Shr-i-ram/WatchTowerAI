#!/usr/bin/env python3
"""
L&T CCTV AI - Video File Demo

Opens a file picker to select a video, then processes it through the
full pipeline (person detection → face recognition → action classification)
and displays the annotated result in real time.

Usage:
    python scripts/video_demo.py                          # opens file picker
    python scripts/video_demo.py --video path/to/video.mp4
    python scripts/video_demo.py --video path/to/video.mp4 --output annotated.mp4

Press 'q' to quit, SPACE to pause/resume.
"""

from __future__ import annotations

import sys
import os
import time
import argparse
import logging
from pathlib import Path
from collections import deque

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure onnxruntime can find CUDA DLLs bundled with PyTorch
def _setup_cuda_path():
    try:
        import torch
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib) and torch_lib not in os.environ.get("PATH", ""):
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(torch_lib)
    except ImportError:
        pass
    try:
        import onnxruntime
        onnxruntime.preload_dlls()
    except (ImportError, AttributeError):
        pass
_setup_cuda_path()
del _setup_cuda_path

import cv2
import numpy as np
import torch

from src.detection.person_detector import PersonDetector
from src.face.face_detector import FaceDetector
from src.face.recognizer import FaceRecognizer
from src.face.gallery import IdentityGallery
from src.action.config import (
    MODEL_SAVE_DIR,
    NUM_FRAMES,
    WEBCAM_ACTION_INTERVAL,
    get_status,
)
from src.action.inference import ActionRecognizer, TemporalActionState
from src.tracking.tracker import TrackedPerson

# ── Configuration ──────────────────────────────────────────────────────────

GALLERY_DIR = PROJECT_ROOT / "models" / "face_gallery"
YOLO_MODEL = str(PROJECT_ROOT / "yolo11m.pt")
YOLO_CONFIDENCE = 0.5
YOLO_IOU = 0.45
SIMILARITY_THRESHOLD = 0.45
SMOOTHING_WINDOW = 5
SMOOTHING_MIN_FRAMES = 3
IDENTITY_REFRESH_INTERVAL = 5
ACTION_BUFFER_SIZE = NUM_FRAMES

# Colors
COLOR_KNOWN = (0, 200, 0)
COLOR_UNKNOWN = (0, 0, 255)
COLOR_BOX = (255, 180, 0)
COLOR_BG = (0, 0, 0)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── File Picker ────────────────────────────────────────────────────────────

def pick_video_file() -> str | None:
    """Open a native file dialog to select a video file."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)

        filetypes = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=filetypes,
        )
        root.destroy()
        return path if path else None
    except Exception:
        return None


# ── Temporal Smoothing ────────────────────────────────────────────────────

class Smoother:
    """Lightweight identity temporal smoother."""

    def __init__(self, window: int = SMOOTHING_WINDOW, min_count: int = SMOOTHING_MIN_FRAMES):
        self.window = window
        self.min_count = min_count
        self._history: deque = deque(maxlen=window)
        self._stable = ("UNKNOWN", 0.0)

    def update(self, identity: str, similarity: float) -> tuple[str, float]:
        self._history.append((identity, similarity))
        counts: dict[str, int] = {}
        sims: dict[str, list[float]] = {}
        for ident, sim in self._history:
            counts[ident] = counts.get(ident, 0) + 1
            sims.setdefault(ident, []).append(sim)
        best = max(counts, key=lambda k: counts[k])
        if counts[best] >= self.min_count or len(self._history) < self.window:
            self._stable = (best, sum(sims[best]) / len(sims[best]))
        return self._stable


# ── Drawing Helpers ────────────────────────────────────────────────────────

def draw_person_boxes(
    frame: np.ndarray,
    tracked: list[TrackedPerson],
    id_map: dict[int, str],
    sim_map: dict[int, float],
) -> np.ndarray:
    """Draw person bounding boxes with identity and track ID labels."""
    overlay = frame.copy()
    for p in tracked:
        x1, y1, x2, y2 = p.bbox.astype(int)
        tid = p.track_id
        ident = id_map.get(tid, "UNKNOWN")
        sim = sim_map.get(tid, 0.0)

        color = COLOR_KNOWN if ident != "UNKNOWN" else COLOR_UNKNOWN
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        # Identity label
        id_text = f"UNKNOWN | {sim*100:.1f}%" if ident == "UNKNOWN" else f"{ident} | {sim*100:.1f}%"
        track_text = f"Track #{tid}"

        fs, ft = 0.6, 2
        (tw, th), bl = cv2.getTextSize(id_text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        lx1, ly1 = x1, y1 - 48 - bl
        lx2, ly2 = x1 + max(tw, 130) + 10, y1 - bl
        if ly1 < 0:
            ly1 = y1 + bl + 5
            ly2 = ly1 + 48

        cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), COLOR_BG, -1)
        cv2.putText(overlay, id_text, (lx1+5, ly1+22), cv2.FONT_HERSHEY_SIMPLEX, fs, color, ft, cv2.LINE_AA)

        ty1 = ly2 + 2
        ty2 = ty1 + 22
        cv2.rectangle(overlay, (lx1, ty1), (lx2, ty2), (40, 40, 40), -1)
        cv2.putText(overlay, track_text, (lx1+5, ty1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

    return overlay


def draw_action_panel(
    frame: np.ndarray,
    action: str,
    confidence: float,
    status: str,
    progress: float,
    paused: bool,
) -> np.ndarray:
    """Draw action info panel + progress bar at bottom of frame."""
    overlay = frame.copy()
    h, w = overlay.shape[:2]

    # ── Action panel ──────────────────────────────────────────────────────
    ph, pw, px = 120, 400, 10
    py = h - ph - 40  # leave room for progress bar

    cv2.rectangle(overlay, (px, py), (px+pw, py+ph), (0, 0, 0), -1)
    cv2.rectangle(overlay, (px, py), (px+pw, py+ph), (255, 255, 255), 1)

    cv2.putText(overlay, "SCENE ACTION", (px+10, py+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(overlay, action, (px+10, py+48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, f"Confidence: {confidence*100:.1f}%", (px+10, py+72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    sc = (0, 0, 255) if status == "SUSPICIOUS" else (0, 200, 0)
    cv2.putText(overlay, f"STATUS: {status}", (px+10, py+100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, sc, 2, cv2.LINE_AA)

    # ── Progress bar ──────────────────────────────────────────────────────
    bar_h = 6
    bar_y = h - bar_h - 4
    bar_w = w - 20
    cv2.rectangle(overlay, (10, bar_y), (10 + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    filled = int(bar_w * progress)
    cv2.rectangle(overlay, (10, bar_y), (10 + filled, bar_y + bar_h), (0, 180, 255), -1)

    # Paused indicator
    if paused:
        cv2.putText(overlay, "PAUSED", (w//2 - 50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

    return overlay


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="L&T CCTV AI — Video Demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file (opens picker if omitted)")
    parser.add_argument("--output", type=str, default=None, help="Save annotated video to this path")
    parser.add_argument("--no-action", action="store_true", help="Skip action recognition (faster)")
    args = parser.parse_args()

    # ── Select video ──────────────────────────────────────────────────────
    video_path = args.video
    if video_path is None:
        print("Opening file picker...")
        video_path = pick_video_file()
        if not video_path:
            print("No file selected. Exiting.")
            sys.exit(0)

    if not Path(video_path).exists():
        print(f"ERROR: File not found: {video_path}")
        sys.exit(1)

    print(f"\nVideo: {video_path}")

    # ── Device ────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"Device: CUDA ({device_name})")
    else:
        print("Device: CPU")

    # ── Load models ───────────────────────────────────────────────────────
    print("\nLoading models...")

    print("  YOLO person detector...")
    detector = PersonDetector(
        model_name=YOLO_MODEL,
        confidence_threshold=YOLO_CONFIDENCE,
        iou_threshold=YOLO_IOU,
    )
    detector.load()

    print("  Face detector (SCRFD)...")
    face_det = FaceDetector()
    face_det.load()

    print("  Face recognizer (ArcFace)...")
    face_rec = FaceRecognizer()
    face_rec.load_from_shared(face_det._analysis)

    print("  Identity gallery...")
    gallery = IdentityGallery(similarity_threshold=SIMILARITY_THRESHOLD, gallery_dir=str(GALLERY_DIR))
    if not gallery.load():
        print("  WARNING: No gallery found. All persons will be UNKNOWN.")

    action_rec = None
    action_state = None
    if not args.no_action:
        print("  Action recognition model...")
        action_rec = ActionRecognizer()
        try:
            action_rec.load()
            action_state = TemporalActionState()
            print(f"  Action model loaded on: {action_rec.device}")
        except FileNotFoundError:
            print(f"  WARNING: No trained action model at {MODEL_SAVE_DIR / 'best_model.pt'}")
            print("  Run 'python train_action.py' first. Skipping action recognition.")
            action_rec = None
        except Exception as e:
            print(f"  WARNING: Could not load action model: {e}")
            action_rec = None

    print("  Done.\n")

    # ── Open video ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps

    print(f"  Resolution:  {width}x{height}")
    print(f"  FPS:         {fps:.1f}")
    print(f"  Frames:      {total_frames}")
    print(f"  Duration:    {duration:.1f}s")
    if action_rec:
        print(f"  Action run:  every {WEBCAM_ACTION_INTERVAL} frames")
        print(f"  Buffer size: {ACTION_BUFFER_SIZE} frames")
    print()

    # ── Output writer (optional) ──────────────────────────────────────────
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"  Saving to: {args.output}")

    # ── State ─────────────────────────────────────────────────────────────
    smoother = Smoother()
    id_cache: dict[int, str] = {}
    sim_cache: dict[int, float] = {}
    last_refresh: dict[int, int] = {}
    frame_count = 0
    action_buffer: deque = deque(maxlen=ACTION_BUFFER_SIZE)
    current_action = "Stand"
    current_conf = 0.0
    current_status = "NORMAL"
    paused = False
    window_name = "L&T CCTV AI — Video Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(width, 1280), min(height, 720))

    print("Controls: q=quit  SPACE=pause/resume")
    print()

    # ── Main loop ─────────────────────────────────────────────────────────
    #loop_count = 1
    try:
        while True:
            if paused:
                key = cv2.waitKey(100) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    paused = False
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                break
                '''
                # Loop: seek back to start
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                loop_count += 1
                frame_count = 0
                # Reset per-loop state
                action_buffer.clear()
                current_action = "Stand"
                current_conf = 0.0
                current_status = "NORMAL"
                id_cache.clear()
                sim_cache.clear()
                last_refresh.clear()
                detector.model.predictor.tracker.reset() if hasattr(detector.model, 'predictor') else None
                print(f"  ── Loop {loop_count} ──")
                '''

            frame_count += 1
            progress = frame_count / max(total_frames, 1)

            # ── Stage 1+3: Detection + Tracking ───────────────────────────
            results = detector.model.track(
                source=frame, persist=True, tracker="botsort.yaml",
                conf=YOLO_CONFIDENCE, iou=YOLO_IOU, classes=[0], verbose=False,
            )

            tracked: list[TrackedPerson] = []
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                tids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for i in range(len(xyxy)):
                    tid = int(tids[i]) if tids is not None else -1
                    tracked.append(TrackedPerson(bbox=xyxy[i].astype(np.int32), confidence=float(confs[i]), track_id=tid))

            visible = {p.track_id for p in tracked if p.track_id >= 0}
            id_map: dict[int, str] = {}
            sim_map: dict[int, float] = {}
            to_id: list[TrackedPerson] = []

            for p in tracked:
                tid = p.track_id
                if tid < 0:
                    continue
                faces = face_det.detect_in_region(frame, p.bbox)
                if not faces:
                    if tid in id_cache:
                        id_map[tid] = id_cache[tid]
                        sim_map[tid] = sim_cache[tid]
                    else:
                        id_map[tid] = "UNKNOWN"
                        sim_map[tid] = 0.0
                    continue

                should_refresh = (
                    tid not in last_refresh
                    or (frame_count - last_refresh[tid]) >= IDENTITY_REFRESH_INTERVAL
                    or tid not in id_cache
                )
                if should_refresh:
                    to_id.append(p)
                else:
                    id_map[tid] = id_cache[tid]
                    sim_map[tid] = sim_cache[tid]

            if to_id and gallery.num_embeddings > 0:
                all_faces, tid_map = [], []
                for p in to_id:
                    faces = face_det.detect_in_region(frame, p.bbox)
                    if faces:
                        all_faces.append(faces[0])
                        tid_map.append(p.track_id)
                if all_faces:
                    rec_faces = face_rec.generate_embeddings_batch(frame, all_faces)
                    for rf, tid in zip(rec_faces, tid_map):
                        m = gallery.match(rf.embedding)
                        id_map[tid] = m.identity
                        sim_map[tid] = m.similarity
                        last_refresh[tid] = frame_count
                        id_cache[tid] = m.identity
                        sim_cache[tid] = m.similarity

            stale = set(last_refresh.keys()) - visible
            for t in stale:
                last_refresh.pop(t, None)
                id_cache.pop(t, None)
                sim_cache.pop(t, None)

            # ── Stage 2: Action Recognition ───────────────────────────────
            if action_rec is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                action_buffer.append(frame_rgb)
                if frame_count % WEBCAM_ACTION_INTERVAL == 0 and len(action_buffer) >= ACTION_BUFFER_SIZE:
                    try:
                        arr = np.stack(list(action_buffer), axis=0)
                        pred = action_rec.predict_video_tensor(arr)
                        current_action, current_conf = action_state.update(pred.action, pred.confidence)
                        current_status = get_status(current_action)
                    except Exception as e:
                        logger.warning(f"Action prediction failed: {e}")

            # ── Annotate ──────────────────────────────────────────────────
            annotated = draw_person_boxes(frame, tracked, id_map, sim_map)

            if action_rec is not None:
                annotated = draw_action_panel(annotated, current_action, current_conf, current_status, progress, paused)
            else:
                # Just draw progress bar
                bar_h, bar_y, bar_w = 6, height - 10, width - 20
                cv2.rectangle(annotated, (10, bar_y), (10+bar_w, bar_y+bar_h), (60, 60, 60), -1)
                cv2.rectangle(annotated, (10, bar_y), (10+int(bar_w*progress), bar_y+bar_h), (0, 180, 255), -1)

            # ── Display ───────────────────────────────────────────────────
            cv2.imshow(window_name, annotated)
            if writer:
                writer.write(annotated)

            # Maintain roughly real-time playback speed
            wait_ms = max(1, int(1000 / fps))
            key = cv2.waitKey(wait_ms) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = True

            # Progress every 100 frames
            if frame_count % 100 == 0:
                print(f"  Frame {frame_count}/{total_frames} ({progress*100:.0f}%) — {current_action} ({current_conf*100:.0f}%)")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        if writer:
            writer.release()
            print(f"\nAnnotated video saved: {args.output}")
        cv2.destroyAllWindows()
        print(f"Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
