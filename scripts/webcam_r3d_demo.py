#!/usr/bin/env python3
"""
L&T CCTV AI — Experimental R3D-18 UCF101 Webcam Demo

Standalone webcam demo using a pretrained R3D-18 model trained on UCF101.
Runs independently from the main Stage 1/2/3 pipeline.

Usage:
    python webcam_r3d_demo.py

Press 'q' to quit.
"""

from __future__ import annotations

import sys
import os
import json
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
from PIL import Image
from torchvision import transforms

# ── Configuration ──────────────────────────────────────────────────────────

NUM_FRAMES = 16
SPATIAL_SIZE = 112
INFERENCE_INTERVAL = 5          # Run model every N frames
SMOOTHING_WINDOW = 5
SMOOTHING_MIN = 3

# Preprocessing stats from the UCF101 training pipeline
MEAN = [0.43216, 0.394666, 0.37645]
STD = [0.22803, 0.22145, 0.216989]

# Normal actions in UCF101 (low-risk / everyday activities)
# These are the UCF101 classes mapped to the user's intent of
# Standing, Sitting, Sneaking, Walking equivalents.
NORMAL_ACTIONS = {
    "WalkingWithDog",    # Walking
    "TaiChi",            # Slow deliberate movement (≈ Standing / Sneaking)
    "Typing",            # Sitting
    "Knitting",          # Sitting
    "PlayingCello",      # Sitting
    "PlayingDaf",        # Sitting
    "PlayingDhol",       # Sitting
    "PlayingFlute",      # Standing / Sitting
    "PlayingGuitar",     # Standing / Sitting
    "PlayingPiano",      # Sitting
    "PlayingSitar",      # Sitting
    "PlayingTabla",      # Sitting
    "PlayingViolin",     # Standing / Sitting
    "ShavingBeard",      # Standing (grooming)
    "BrushingTeeth",     # Standing (grooming)
    "ApplyEyeMakeup",    # Sitting (grooming)
    "ApplyLipstick",     # Sitting (grooming)
    "BlowDryHair",       # Standing (grooming)
    "BlowingCandles",    # Low-risk celebration
    "Haircut",           # Standing (grooming)
    "HeadMassage",       # Low-risk
    "Mixing",            # Kitchen
    "MoppingFloor",      # Cleaning
    "WritingOnBoard",    # Standing
    "Billiards",         # Low-risk sport
    "Drumming",          # Sitting / Standing
    "Archery",           # Low-risk sport
    "FrisbeeCatch",      # Low-risk sport
    "JugglingBalls",     # Low-risk
    "SalsaSpin",         # Dancing
    "TableTennisShot",   # Low-risk sport
    "YoYo",              # Low-risk
    "PizzaTossing",      # Kitchen
    "MilitaryParade",    # Walking / marching
    "YoYo",
}

# ── Logging ────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── UCF101 Class Labels ───────────────────────────────────────────────────

UCF101_CLASSES = [
    "ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling",
    "BalanceBeam", "BandMarching", "BaseballPitch", "Basketball",
    "BasketballDunk", "BenchPress", "Biking", "Billiards",
    "BlowDryHair", "BlowingCandles", "BodyWeightSquats", "Bowling",
    "BoxingPunchingBag", "BoxingSpeedBag", "BreastStroke", "BrushingTeeth",
    "CleanAndJerk", "CliffDiving", "CricketBowling", "CricketShot",
    "CuttingInKitchen", "Diving", "Drumming", "Fencing",
    "FieldHockeyPenalty", "FloorGymnastics", "FrisbeeCatch", "FrontCrawl",
    "GolfSwing", "Haircut", "Hammering", "HammerThrow",
    "HandstandPushups", "HandstandWalking", "HeadMassage", "HighJump",
    "HorseRace", "HorseRiding", "HulaHoop", "IceDancing",
    "JavelinThrow", "JugglingBalls", "JumpingJack", "JumpRope",
    "Kayaking", "Knitting", "LongJump", "Lunges",
    "MilitaryParade", "Mixing", "MoppingFloor", "Nunchucks",
    "ParallelBars", "PizzaTossing", "PlayingCello", "PlayingDaf",
    "PlayingDhol", "PlayingFlute", "PlayingGuitar", "PlayingPiano",
    "PlayingSitar", "PlayingTabla", "PlayingViolin", "PoleVault",
    "PommelHorse", "PullUps", "Punch", "PushUps",
    "Rafting", "RockClimbingIndoor", "RopeClimbing", "Rowing",
    "SalsaSpin", "ShavingBeard", "Shotput", "SkateBoarding",
    "Skiing", "Skijet", "SkyDiving", "SoccerJuggling",
    "SoccerPenalty", "StillRings", "SumoWrestling", "Surfing",
    "Swing", "TableTennisShot", "TaiChi", "TennisSwing",
    "ThrowDiscus", "TrampolineJumping", "Typing", "UnevenBars",
    "VolleyballSpiking", "WalkingWithDog", "WallPushups", "WritingOnBoard",
    "YoYo",
]


def get_status(action: str) -> str:
    """Classify a UCF101 action as NORMAL or SUSPICIOUS."""
    return "NORMAL" if action in NORMAL_ACTIONS else "SUSPICIOUS"


# ── Model Loading ──────────────────────────────────────────────────────────

def load_r3d18_model(device: str = "cuda"):
    """
    Load the pretrained R3D-18 UCF101 model from Hugging Face.

    Returns:
        (model, class_names, device_str)
    """
    from huggingface_hub import hf_hub_download
    from hac.video.models.classifier import Video3DCNN

    print("  Downloading model from HuggingFace...")
    config_path = hf_hub_download(repo_id="dronefreak/r3d-18-ucf101", filename="config.json")
    weights_path = hf_hub_download(repo_id="dronefreak/r3d-18-ucf101", filename="r3d18-ufc101-split-1.pth")

    with open(config_path) as f:
        config = json.load(f)

    print(f"  Config: {config.get('model_type', 'r3d_18')}, {config.get('num_classes', 101)} classes")

    model = Video3DCNN(
        num_classes=config["num_classes"],
        model_name=config["model_type"],
        pretrained=False,
    )

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Move to device
    if device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")

    model = model.to(dev)
    model.eval()

    return model, UCF101_CLASSES, str(dev)


# ── Preprocessing ──────────────────────────────────────────────────────────

def build_transform():
    """Build the preprocessing transform matching the repository's pipeline."""
    return transforms.Compose([
        transforms.Resize((128, 171)),
        transforms.CenterCrop(SPATIAL_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def preprocess_frames(frames: list[np.ndarray], transform) -> torch.Tensor:
    """
    Preprocess a list of RGB frames into model input.

    Args:
        frames: List of (H, W, 3) uint8 RGB frames.
        transform: torchvision transform pipeline.

    Returns:
        Tensor of shape (1, 3, T, H, W) ready for model input.
    """
    transformed = []
    for frame in frames:
        pil = Image.fromarray(frame)
        transformed.append(transform(pil))

    # Stack: (T, C, H, W) → (C, T, H, W) → add batch dim
    video = torch.stack(transformed).permute(1, 0, 2, 3)
    return video.unsqueeze(0)


# ── Temporal Smoother ─────────────────────────────────────────────────────

class Smoother:
    def __init__(self, window: int = SMOOTHING_WINDOW, min_count: int = SMOOTHING_MIN):
        self.window = window
        self.min_count = min_count
        self._history: deque = deque(maxlen=window)
        self._stable = ("Unknown", 0.0)

    def update(self, action: str, confidence: float) -> tuple[str, float]:
        self._history.append((action, confidence))
        counts: dict[str, int] = {}
        sims: dict[str, list[float]] = {}
        for act, conf in self._history:
            counts[act] = counts.get(act, 0) + 1
            sims.setdefault(act, []).append(conf)
        best = max(counts, key=lambda k: counts[k])
        if counts[best] >= self.min_count or len(self._history) < self.window:
            self._stable = (best, sum(sims[best]) / len(sims[best]))
        return self._stable


# ── Drawing ────────────────────────────────────────────────────────────────

def draw_overlay(
    frame: np.ndarray,
    action: str,
    confidence: float,
    status: str,
    fps: float,
    model_name: str,
) -> np.ndarray:
    """Draw the action info panel on the frame."""
    overlay = frame.copy()
    h, w = overlay.shape[:2]

    # ── Main panel (top-left) ─────────────────────────────────────────────
    ph = 150
    pw = 380
    px, py = 10, 10

    # Semi-transparent background
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (0, 0, 0), -1)
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (255, 255, 255), 1)

    # Title
    cv2.putText(overlay, f"{model_name} — UCF101", (px + 10, py + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

    # Action
    cv2.putText(overlay, "ACTION:", (px + 10, py + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(overlay, action, (px + 10, py + 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    # Confidence
    cv2.putText(overlay, f"CONFIDENCE: {confidence * 100:.1f}%", (px + 10, py + 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # Status
    sc = (0, 0, 255) if status == "SUSPICIOUS" else (0, 200, 0)
    cv2.putText(overlay, f"STATUS: {status}", (px + 10, py + 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, sc, 2, cv2.LINE_AA)

    # ── FPS (bottom-right) ────────────────────────────────────────────────
    fps_text = f"FPS: {fps:.1f}"
    (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    fx = w - tw - 20
    fy = h - 15
    cv2.rectangle(overlay, (fx - 5, fy - th - 5), (fx + tw + 5, fy + 5), (0, 0, 0), -1)
    cv2.putText(overlay, fps_text, (fx, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    return overlay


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
        path = filedialog.askopenfilename(title="Select a video file", filetypes=filetypes)
        root.destroy()
        return path if path else None
    except Exception:
        return None


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="R3D-18 UCF101 — Experimental Webcam Demo")
    parser.add_argument("--video", type=str, default=None, help="Video file (opens picker if omitted)")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU inference")
    args = parser.parse_args()

    print()
    print("=" * 55)
    print("  R3D-18 UCF101 — Experimental Action Recognition Demo")
    print("=" * 55)
    print()

    # ── Device ────────────────────────────────────────────────────────────
    if args.no_gpu or not torch.cuda.is_available():
        device = "cpu"
        print("Device: CPU (CUDA unavailable or --no-gpu)")
    else:
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Device: CUDA (GPU: {gpu_name})")

    # ── Load model ────────────────────────────────────────────────────────
    print("\nLoading R3D-18 model...")
    try:
        model, class_names, device_str = load_r3d18_model(device)
    except Exception as e:
        print(f"ERROR: Could not load model: {e}")
        sys.exit(1)

    transform = build_transform()
    smoother = Smoother()

    print(f"Model: R3D-18 UCF101 ({len(class_names)} classes)")
    print(f"Device: {device_str}")
    print(f"Buffer: {NUM_FRAMES} frames")
    print(f"Inference: every {INFERENCE_INTERVAL} frames")
    print(f"Normal actions: {len(NORMAL_ACTIONS)} classes mapped")
    print()

    # ── Select video or open webcam ───────────────────────────────────────
    video_path = args.video
    use_webcam = False

    if video_path is None:
        print("Opening file picker...")
        video_path = pick_video_file()
        if video_path:
            print(f"Selected: {video_path}")
        else:
            print("No file selected. Falling back to webcam...")
            use_webcam = True

    if not use_webcam and not Path(video_path).exists():
        print(f"ERROR: File not found: {video_path}")
        sys.exit(1)

    # ── Open video source ─────────────────────────────────────────────────
    if use_webcam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Could not open webcam.")
            sys.exit(1)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_val = 30.0
        total_frames = 0
        print("Webcam opened.")
    else:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"ERROR: Could not open video: {video_path}")
            sys.exit(1)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_val = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps_val
        print(f"Video: {width}x{height}, {fps_val:.1f} FPS, {total_frames} frames ({duration:.1f}s)")

    print()
    print("Controls: q=quit")
    print()

    # ── State ─────────────────────────────────────────────────────────────
    frame_buffer: deque = deque(maxlen=NUM_FRAMES)
    frame_count = 0
    current_action = "Unknown"
    current_conf = 0.0
    current_status = "NORMAL"
    fps_counter = 0.0
    fps_display = 0.0
    last_fps_time = time.perf_counter()

    window_name = "R3D-18 UCF101 — Experimental Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(width, 1280), min(height, 720))

    # ── Main loop ─────────────────────────────────────────────────────────
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                if use_webcam:
                    logger.warning("Failed to read frame. Retrying...")
                    time.sleep(0.01)
                    continue
                else:
                    # Loop the video
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    frame_buffer.clear()
                    frame_count = 0
                    current_action = "Unknown"
                    current_conf = 0.0
                    print("  ── Video looped ──")

            frame_count += 1

            # Convert to RGB and add to buffer
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_buffer.append(frame_rgb)

            # ── Run inference periodically ────────────────────────────────
            if (
                frame_count % INFERENCE_INTERVAL == 0
                and len(frame_buffer) >= NUM_FRAMES
            ):
                try:
                    # Sample frames uniformly from buffer
                    buf_list = list(frame_buffer)
                    indices = np.linspace(0, len(buf_list) - 1, NUM_FRAMES).astype(int)
                    sampled = [buf_list[i] for i in indices]

                    # Preprocess
                    video_tensor = preprocess_frames(sampled, transform)
                    video_tensor = video_tensor.to(next(model.parameters()).device)

                    # Inference
                    with torch.no_grad():
                        outputs = model(video_tensor)
                        probs = torch.softmax(outputs, dim=1)

                    pred_idx = int(probs.argmax(dim=1)[0])
                    pred_conf = float(probs[0, pred_idx])
                    pred_action = class_names[pred_idx]

                    # Smooth
                    current_action, current_conf = smoother.update(pred_action, pred_conf)
                    current_status = get_status(current_action)

                except Exception as e:
                    logger.warning(f"Inference failed: {e}")

            # ── FPS ───────────────────────────────────────────────────────
            fps_counter += 1
            now = time.perf_counter()
            if now - last_fps_time >= 1.0:
                fps_display = fps_counter / (now - last_fps_time)
                fps_counter = 0
                last_fps_time = now

            # ── Draw overlay ──────────────────────────────────────────────
            annotated = draw_overlay(
                frame, current_action, current_conf, current_status,
                fps_display, "R3D-18",
            )

            cv2.imshow(window_name, annotated)

            wait_ms = 1 if use_webcam else max(1, int(1000 / fps_val))
            key = cv2.waitKey(wait_ms) & 0xFF
            if key == ord("q"):
                break

            # Progress for video files
            if not use_webcam and frame_count % 100 == 0:
                prog = frame_count / max(total_frames, 1) * 100
                print(f"  Frame {frame_count}/{total_frames} ({prog:.0f}%) — {current_action} ({current_conf*100:.0f}%) [{current_status}]")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
