# L&T CCTV AI — Integrated Monitoring Prototype

An AI-based employee monitoring proof of concept built for L&T's CCTV surveillance system.

**Stage 1**: Real-time person detection + face-based identity recognition  
**Stage 2**: Scene-level action recognition (13 actions → NORMAL/SUSPICIOUS classification)  
**Stage 3**: BoT-SORT person tracking, entry/exit monitoring & activity logging  
**Stage 4**: Prompt-free object identification (YOLOE) & object suspicion alerts  
**Stage 5**: Spatial estimation — distance & size for detected people/objects (UniDepth V2)  
**Stage 6**: Incident reporting, video evidence & email notification for suspicious objects

---

## Table of Contents

1. [Architecture](#architecture)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Stage 1: Person Identification](#stage-1-person-identification)
6. [Stage 2: Action Recognition](#stage-2-action-recognition)
7. [Stage 3: Person Tracking & Monitoring](#stage-3-person-tracking--monitoring)
8. [Stage 4: Object Identification & Suspicion](#stage-4-object-identification--suspicion)
9. [Configuration](#configuration)
9.5. [Stage 5: Spatial Estimation](#stage-5-spatial-estimation-unidepth-v2)
9.6. [Stage 6: Incident Reporting & Email](#stage-6-incident-reporting--email-notification)
10. [Pipeline Explained](#pipeline-explained)
11. [Monitoring Logs](#monitoring-logs)
12. [Known Limitations](#known-limitations)
13. [Project Structure](#project-structure)
14. [Roadmap](#roadmap)

---

## Architecture

```
                         LIVE WEBCAM
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
  STAGE 1+3: PERSON     STAGE 2: ACTION      STAGE 4: OBJECT
  Detection + Tracking   Classification      Identification
          │                   │                   │
  YOLO11m + BoT-SORT    Rolling Buffer      YOLOE-26L-Seg-PF
          │                   │              (Prompt-Free)
  SCRFD + ArcFace            ▼                   │
          │            VideoMAE Model         4585-class vocab
  Identity Gallery           │                   │
          │                  ▼                   ▼
  Session Manager       Scene Action       Object Labels
  Activity Timeline          │              + Bounding Boxes
          │                  ▼                   │
          ▼           NORMAL / SUSPICIOUS        ▼
  Monitoring Logs                        OBJECT SUSPICIOUS
  (structured JSON)                         ALERT
```

### Stage 3 — Session Lifecycle

```
Person enters camera view
      ↓
New Track ID (BoT-SORT)
      ↓
Entry confirmed (3 consecutive frames)
      ↓
PersonSession created
      ↓
  ┌──────────────────────────────────────┐
  │ While person is visible:             │
  │   • Update identity (face recog.)    │
  │   • Record scene actions (Stage 2)   │
  │   • Track ID persists across frames  │
  └──────────────────────────────────────┘
      ↓
Person leaves camera view
      ↓
Grace period (30 frames ≈ 1s)
      ↓
  ├── Person returns → Continue session
  │
  └── Timeout expires → EXIT recorded
                         ↓
                   Session finalized
                         ↓
                   Saved to JSON log
```

---

## Requirements

### Hardware

- **GPU**: NVIDIA GPU with CUDA support (tested on RTX 4060 Ti / RTX 4060 Laptop)
- **Webcam**: USB or built-in webcam (for live demo)
- **RAM**: ≥ 8 GB recommended
- **VRAM**: ≥ 4 GB for training, ≥ 2 GB for inference

### Software

- Python 3.13+ (tested on 3.13.2)
- CUDA 13.0 (via PyTorch) + cuDNN
- NVIDIA GPU drivers (latest recommended)
- Windows (primary), Linux (compatible)

---

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd lnt-cctv-ai
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/macOS
```

### 3. Install PyTorch with CUDA 13.0

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Verify GPU availability

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

---

## Quick Start

```bash
# 1. Set up environment (see Installation above)

# 2. (Optional) Add enrollment photos for person identification
#    Place photos in data/identities/<name>/ and run:
python scripts/build_gallery.py

# 3. Train the action recognition model
python train_action.py

# 4. Run the complete integrated demo
python scripts/webcam_demo.py
```

---

## Stage 1: Person Identification

### Identity Enrollment

```bash
mkdir -p data/identities/shriram
cp photos/shriram_01.jpg data/identities/shriram/01.jpg
cp photos/shriram_02.jpg data/identities/shriram/02.jpg
```

### Building the Gallery

```bash
python scripts/build_gallery.py
```

---

## Stage 2: Action Recognition

### Action Classes

| # | Action | Status |
|---|--------|--------|
| 1 | Fall | SUSPICIOUS |
| 2 | Grab | SUSPICIOUS |
| 3 | Gun | SUSPICIOUS |
| 4 | Hit | SUSPICIOUS |
| 5 | Kick | SUSPICIOUS |
| 6 | LyingDown | SUSPICIOUS |
| 7 | Run | SUSPICIOUS |
| 8 | Sit | NORMAL |
| 9 | Stand | NORMAL |
| 10 | Sneak | NORMAL |
| 11 | Struggle | SUSPICIOUS |
| 12 | Throw | SUSPICIOUS |
| 13 | Walk | NORMAL |

### Training

```bash
python train_action.py
```

### Testing on a Video

```bash
python test_action.py --video path/to/video.mp4
```

---

## Stage 4: Object Identification & Suspicion

### Overview

Stage 4 adds an independent object-identification stream using **YOLOE-26L-Seg-PF** in prompt-free mode. The model detects objects from its complete built-in vocabulary (4585 classes) without any custom prompts or class restrictions.

### How It Works

1. **YOLOE Prompt-Free Detection**: The model runs on every Nth webcam frame and detects all objects it recognizes from its full vocabulary — no `set_classes()` or custom prompts.

2. **Suspicious Object Checking**: Every detected label is checked against a centralized `SUSPICIOUS_OBJECTS` list (defined in `src/object_detection/config.py`).

3. **Temporal Confirmation**: A suspicious object must appear consistently across at least 3 of the last 5 inference frames before raising an **OBJECT SUSPICIOUS ALERT**. This prevents false positives from single-frame misdetections.

4. **Independent Signals**: Action suspicion (Stage 2) and object suspicion (Stage 4) are displayed independently — both can be active simultaneously.

### Suspicious Objects List

The following labels trigger an OBJECT SUSPICIOUS ALERT (defined in `src/object_detection/config.py`):

**Firearms**: gun, handgun, machine gun, rifle, shotgun  
**Bladed weapons**: knife, kitchen knife, steak knife, machete, dagger, sword, spear, razor blade, blade, razor  
**General threats**: weapon, bomb, bullet  
**Tools**: scissors, shears, hammer, mallet, handsaw, saw, crowbar  
**Medical/restraint**: syringe, handcuff  
**Hazards**: fire, flame, explosion, firecracker, firework, fuel, smoke, chemical compound

### Display

The display shows both signals independently:

```
┌──────────────────────────────────────────────┐
│  FPS: 28.4  |  Persons: 2                   │
│                                              │
│  ┌────────────────┐   ┌──────────────────┐  │
│  │  Shriram       │   │ OBJECT SUSPICIOUS │  │
│  │  Track #7      │   │ ALERT: Knife     │  │
│  └────────────────┘   └──────────────────┘  │
│                                              │
│  ACTION STATUS: NORMAL     SCENE ACTION: WALK│
│  OBJECT STATUS: SUSPICIOUS  Confidence: 91% │
│  Active Tracks: 1                            │
└──────────────────────────────────────────────┘
```

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `YOLOE_CONFIDENCE_THRESHOLD` | `0.35` | Minimum detection confidence |
| `OBJECT_INFERENCE_INTERVAL` | `3` | Run YOLOE every N frames |
| `OBJECT_ALERT_CONFIRM_FRAMES` | `3` | Frames needed to confirm alert |
| `OBJECT_ALERT_HISTORY_SIZE` | `5` | Sliding window for confirmation |

Edit `src/object_detection/config.py` to adjust these values.

### Running

Stage 4 is automatically loaded by the main webcam demo:

```bash
python scripts/webcam_demo.py
```

If YOLOE cannot be loaded, the demo continues without object detection and prints a warning.

---

## Stage 5: Spatial Estimation (UniDepth V2)

### Overview

Stage 5 adds **distance and physical size estimation** for all detected people and objects using **UniDepth V2**, a monocular metric depth estimation model. This gives the system spatial awareness — knowing not just who and what is in the scene, but how far away they are and how large they appear.

### How It Works

1. **UniDepth V2** runs on selected webcam frames and produces a full metric depth map plus predicted camera intrinsics.

2. **One depth map per inference frame** — all detected people and objects share the same depth map (efficient).

3. For each detected entity:
   - **Distance**: Median depth of valid pixels in the entity's region (uses segmentation masks for YOLOE objects when available).
   - **Size**: Pixel dimensions × depth / focal length (pinhole camera model).

4. Results are displayed as estimates:
   ```
   Distance: ~2.4 m
   Size: ~0.52m x 1.73m
   ```

### Architecture

```
Webcam Frame
     │
     ├──→ Existing YOLO / YOLOE Detection ──→ Bounding Boxes + Labels
     │
     └──→ UniDepth V2 ──→ Depth Map + Intrinsics
               │
               ├──→ Person A: distance + size
               ├──→ Person B: distance + size
               └──→ Object: distance + size
```

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `UNIDEPTH_MODEL` | `lpiccinelli/unidepth-v2-vitl14` | HuggingFace model ID |
| `SPATIAL_INFERENCE_INTERVAL` | `5` | Run depth estimation every N frames |
| `SPATIAL_FOR_PERSONS` | `True` | Estimate distance/size for tracked people |
| `SPATIAL_FOR_OBJECTS` | `True` | Estimate distance/size for YOLOE objects |

Edit `src/spatial/config.py` to adjust these values.

### Important Notes

- **Estimates only** — all distance and size values are AI-based estimates from monocular RGB imagery, not precision measurements.
- **Spatial info is independent** of action and object suspicion logic.
- **UniDepth V2** produces metric depth (metres), not relative depth.
- Model loads once at startup and runs on GPU when available.

### Installation

UniDepth V2 is installed from a local clone:

```bash
cd external/unidepth
pip install -e .
```

This is handled automatically if the `external/unidepth/` directory exists.

---

## Stage 6: Incident Reporting & Email Notification

### Overview

Stage 6 adds an automated incident reporting pipeline for confirmed suspicious-object detections. When the existing object-suspicion system (Stage 4) confirms a suspicious object, the system:

1. **Records footage** — a rolling video buffer preserves footage before, during, and after the event.
2. **Tracks the event** — the incident lifecycle manages start, continuation, and graceful finalization with a configurable grace period.
3. **Generates evidence** — produces an MP4 clip with annotated frames showing what was detected.
4. **Identifies individuals** — records recognized people observed during the event (without falsely attributing the object to them).
5. **Writes a summary** — a factual, template-based incident paragraph.
6. **Sends an email** — delivers the incident report with video attachment via the Resend API.

### Trigger Flow

```
YOLOE detects suspicious object
          ↓
Temporal confirmation (Stage 4)
          ↓
OBJECT SUSPICIOUS EVENT STARTS
          ↓
Collect footage + metadata
          ↓
Grace period after detections stop
          ↓
EVENT FINALIZED
          ↓
Generate clip + summary
          ↓
Send one email with evidence
```

Only **object-based suspicion** triggers incident reporting at this stage. Action-based suspicion does not generate emails.

### Email Configuration

Create a `.env` file in the project root:

```bash
RESEND_API_KEY=your_api_key_here
INCIDENT_EMAIL_RECIPIENT=shriramng2016@gmail.com
INCIDENT_EMAIL_SENDER=onboard@resend.dev
```

The `.env` file is gitignored and must not be committed.

A `.env.example` template is provided for reference.

### Incident Evidence

All incident data is saved to the `incidents/` directory:

```
incidents/
├── INC-20260831-143210-001.json    # Incident metadata report
├── INC-20260831-143210-001.mp4    # Video evidence clip
├── INC-20260831-144503-002.json
└── INC-20260831-144503-002.mp4
```

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `VIDEO_BUFFER_SECONDS` | `15` | Seconds of rolling footage kept in memory |
| `EVENT_GRACE_PERIOD_SECONDS` | `5` | Seconds after last detection before event ends |
| `PRE_EVENT_PADDING_SECONDS` | `3` | Extra seconds of footage before event start |
| `POST_EVENT_PADDING_SECONDS` | `3` | Extra seconds of footage after event end |
| `MAX_ATTACHMENT_BYTES` | `4 MB` | Max email attachment size |

Edit `src/incident/config.py` to adjust these values.

### Important Notes

- **One email per event** — a continuous suspicious-object episode produces exactly one incident report and one email.
- **No false attribution** — individuals are described as "observed during the event", not as responsible for the suspicious object.
- **Graceful failure** — if email delivery fails, the incident report and video are still saved locally.
- **Non-blocking** — video generation and email sending do not freeze the live webcam feed.

---

## Stage 3: Person Tracking & Monitoring

### How It Works

Stage 3 extends the system with **persistent person tracking** and **session-based monitoring**:

1. **BoT-SORT Tracking**: The same YOLO detections are fed into BoT-SORT, which assigns persistent track IDs to each person. The same person keeps the same ID across consecutive frames.

2. **Session Lifecycle**: When a tracked person is confirmed (appears for 3+ consecutive frames), a `PersonSession` is created recording their entry time. When they leave and don't return within 30 frames (~1 second), the session is finalized with an exit time.

3. **Identity Stability**: Once a person is identified with high confidence (similarity ≥ 0.50), their identity is "locked in" and will not revert to UNKNOWN on a single missed face detection. This handles cases where a person turns away briefly.

4. **Activity Timeline**: While a person is present, scene-level actions from Stage 2 are recorded in their activity timeline. Consecutive frames with the same action are merged into single segments. These are explicitly labeled as **scene activities observed during the person's presence** — not actions performed by that person.

5. **Structured Logging**: Completed sessions are saved to JSON log files in the `logs/` directory. Each application run creates a new timestamped log file so sessions are never overwritten.

### Running the Complete System

```bash
python scripts/webcam_demo.py
```

The display shows:

```
┌──────────────────────────────────────────────┐
│  FPS: 28.4  |  Persons: 2                   │
│                                              │
│  ┌────────────────┐                          │
│  │  Shriram       │                          │
│  │  Track #7      │  ← person bounding box   │
│  └────────────────┘    with identity + ID    │
│                                              │
│  SCENE ACTION: WALK                          │
│  Confidence: 91.4%                           │
│  STATUS: NORMAL                              │
│  Active Tracks: 1                            │
└──────────────────────────────────────────────┘
```

### Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit (saves all monitoring logs) |
| `r` | Reload identity gallery |

### Monitoring Log Structure

Each completed session is saved with the following information:

```json
{
  "identity": "Shriram",
  "track_id": 7,
  "entry_time": "2026-08-25T10:31:04+00:00",
  "exit_time": "2026-08-25T10:33:10+00:00",
  "duration_seconds": 126.0,
  "scene_activity_timeline": [
    {
      "action": "WALK",
      "start_time": "2026-08-25T10:31:04+00:00",
      "end_time": "2026-08-25T10:31:20+00:00",
      "status": "NORMAL",
      "duration_seconds": 16.0
    },
    {
      "action": "RUN",
      "start_time": "2026-08-25T10:32:45+00:00",
      "end_time": "2026-08-25T10:32:52+00:00",
      "status": "SUSPICIOUS",
      "duration_seconds": 7.0
    }
  ],
  "scene_actions_observed": ["WALK", "RUN"],
  "suspicious_actions_observed": ["RUN"]
}
```

---

## Experimental: R3D-18 UCF101 Webcam Demo

An independent action-recognition experiment using a pretrained R3D-18 model trained on UCF101. This runs separately from the main Stage 1/2/3 pipeline.

### External Dependency

The demo uses the [human-action-classification](https://github.com/dronefreak/human-action-classification) repository, cloned into `external/human-action-classification/` and installed in editable mode. The model is loaded from HuggingFace: [dronefreak/r3d-18-ucf101](https://huggingface.co/dronefreak/r3d-18-ucf101).

### Running

```bash
python webcam_r3d_demo.py                          # opens file picker
python webcam_r3d_demo.py --video path/to/video.mp4  # specific video
python webcam_r3d_demo.py --no-gpu                   # force CPU
```

The demo also falls back to webcam if no video is selected.

### NORMAL / SUSPICIOUS Rule

The following UCF101 actions are classified as **NORMAL**:

WalkingWithDog, TaiChi, Typing, Knitting, PlayingCello, PlayingDaf, PlayingDhol, PlayingFlute, PlayingGuitar, PlayingPiano, PlayingSitar, PlayingTabla, PlayingViolin, ShavingBeard, BrushingTeeth, ApplyEyeMakeup, ApplyLipstick, BlowDryHair, BlowingCandles, Haircut, HeadMassage, Mixing, MoppingFloor, WritingOnBoard, Billiards, Drumming, Archery, FrisbeeCatch, JugglingBalls, SalsaSpin, TableTennisShot, MilitaryParade, YoYo, PizzaTossing

**Every other UCF101 action** is classified as **SUSPICIOUS**.

### Display

```
┌────────────────────────────────────────────┐
│  R3D-18 — UCF101                          │
│                                            │
│  ACTION: WalkingWithDog                    │
│  CONFIDENCE: 87.4%                         │
│  STATUS: NORMAL                            │
│                              FPS: 24.3     │
└────────────────────────────────────────────┘
```

This experiment does **not** replace or modify the existing Stage 2 action-recognition system.

---

## Configuration

### Stage 3 Configuration (in `src/monitoring/config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TRACKER_CONFIG` | `"botsort.yaml"` | Ultralytics tracker config |
| `EXIT_GRACE_FRAMES` | `30` | Frames before exit is confirmed (~1s at 30fps) |
| `ENTRY_CONFIRM_FRAMES` | `3` | Frames before a track becomes a session |
| `IDENTITY_LOCK_THRESHOLD` | `0.50` | Similarity to lock identity (won't revert to UNKNOWN) |
| `IDENTITY_UNLOCK_FRAMES` | `60` | Frames without face before identity is re-evaluated |
| `ACTIVITY_MIN_SEGMENT_SECONDS` | `1.0` | Min duration for an activity segment |
| `LOG_DIR` | `logs/` | Directory for monitoring log files |

---

## Pipeline Explained

### Complete Three-Stage Pipeline

1. **YOLO11m** detects all persons in the frame
2. **BoT-SORT** assigns persistent track IDs across frames
3. For each tracked person, **SCRFD** detects their face within their bounding box
4. **ArcFace** generates a 512-d embedding for face recognition
5. The embedding is compared against the **identity gallery** using cosine similarity
6. **SessionManager** creates/updates/finalizes person sessions
7. **Stage 2 VideoMAE** classifies the overall scene action from a rolling frame buffer
8. Scene actions are recorded in each active person's **activity timeline**
9. On exit, sessions are saved to **structured JSON logs**

---

## Monitoring Logs

Logs are saved to `logs/session_YYYYMMDD_HHMMSS.json`.

Each application run creates a new file. Multiple runs produce multiple log files that can be inspected independently.

---

## Known Limitations

### Stage 1
- Identification only works when the face is visible
- Lighting and scale sensitivity
- Gallery rebuild replaces all embeddings

### Stage 2
- Scene-level only — actions are NOT attributed to individual people
- 16-frame temporal context
- Training dataset bias

### Stage 3
- Single camera only — no cross-camera ReID
- Temporary tracker ID switches may occur with heavy occlusion
- Scene activities recorded during a person's presence do NOT imply the person performed those actions

### Stage 4
- Object detection is independent of person tracking — objects are not associated with individual people
- The suspicious-object list is a prototype heuristic, not a real security policy
- Prompt-free mode may produce unexpected labels from the model's 4585-class vocabulary
- YOLOE inference adds GPU load; reduce `OBJECT_INFERENCE_INTERVAL` if FPS drops

### Stage 6
- Only object-based suspicion triggers incident reporting (action suspicion is ignored for emails)
- Email delivery requires valid Resend API key and sender domain verification
- Incident clips are kept short for email attachment limits (~4 MB max)
- Individuals are described as "observed during the event", not attributed as responsible
- Template-based summaries — no LLM-generated natural language

---

## Project Structure

```
lnt-cctv-ai/
├── archive/                          # Kaggle action recognition dataset
├── data/identities/                  # Stage 1: Enrollment photographs
├── external/                         # External dependencies (gitignored)
│   └── human-action-classification/  # R3D-18 UCF101 repo (auto-cloned)
├── logs/                             # Stage 3: Monitoring session logs
├── models/
│   ├── face_gallery/                 # Stage 1: Generated gallery
│   └── action_model/                 # Stage 2: Trained action model
├── results/                          # Stage 2: Training evaluation results
├── src/
│   ├── detection/person_detector.py  # YOLO11m person detection
│   ├── face/                         # SCRFD + ArcFace + Gallery    │   ├── action/                       # Stage 2: Action recognition
    │   ├── tracking/tracker.py           # Stage 3: BoT-SORT tracker wrapper
    │   ├── monitoring/                   # Stage 3: Session + Activity + Logger
│   ├── object_detection/             # Stage 4: YOLOE object detection
│   │   ├── config.py                 # Suspicious objects + thresholds
│   │   ├── detector.py               # YOLOE prompt-free detector
│   │   ├── alert.py                  # Temporal confirmation state
│   │   └── visualization.py          # Object boxes + alert overlay
│   ├── spatial/                      # Stage 5: UniDepth V2 spatial estimation
│   │   ├── config.py                 # Spatial estimation settings
│   │   ├── depth_estimator.py        # UniDepth V2 model wrapper
│   │   ├── size_calculator.py        # Pinhole camera size estimation
│   │   └── visualization.py          # Distance/size overlay drawing
│   ├── incident/                     # Stage 6: Incident reporting & email
│   │   ├── config.py                 # Incident settings + paths
│   │   ├── event.py                  # IncidentEvent lifecycle manager
│   │   ├── video_buffer.py           # Rolling video buffer
│   │   ├── clip_generator.py         # MP4 incident clip generation
│   │   ├── summary.py                # Incident summary generator
│   │   └── email_notifier.py         # Resend email delivery
│   │   ├── config.py                 # Stage 3 configuration
│   │   ├── session.py                # Person session lifecycle
│   │   ├── activity_timeline.py      # Action timeline per person
│   │   └── logger.py                 # Structured JSON log storage
│   ├── camera/webcam.py              # OpenCV webcam capture
│   └── visualization/overlay.py      # Bounding boxes + labels
├── scripts/
│   ├── build_gallery.py              # Stage 1: Build identity gallery
│   ├── webcam_demo.py                # Integrated demo (Stage 1+2+3)
│   ├── video_demo.py                 # Video file demo with full pipeline
│   └── webcam_r3d_demo.py            # Experimental R3D-18 UCF101 demo
├── incidents/                        # Stage 6: Incident clips + reports
├── train_action.py                   # Stage 2: Train action recognition
├── test_action.py                    # Stage 2: Offline action test
├── .env.example                      # Email config template
├── .env                              # Email config (gitignored)
└── requirements.txt
```

---

## Roadmap

### Stage 1 (Complete) ✅
- Real-time person detection (YOLO11m)
- Face detection and alignment (SCRFD)
- ArcFace identity recognition
- Identity gallery management
- Live webcam overlay with temporal smoothing

### Stage 2 (Complete) ✅
- Scene-level action recognition (VideoMAE)
- 13 action classes
- Configurable suspicious/normal classification
- Automated training pipeline
- Offline testing script

### Stage 3 (Complete) ✅
- BoT-SORT persistent person tracking
- Entry/exit detection with grace periods
- Identity stability and lock-in
- Scene activity timeline per person
- Structured JSON monitoring logs
- Graceful shutdown with session finalization

### Stage 4 (Complete) ✅
- YOLOE-26L-Seg-PF prompt-free object detection (4585 classes)
- Centralized suspicious-object list (35 labels)
- Temporal confirmation for alerts
- Independent object suspicion display
- Coexists with existing action-based suspicion

### Stage 5 (Complete) ✅
- UniDepth V2 metric depth estimation
- Distance estimation for tracked people and YOLOE objects
- Physical size estimation using pinhole camera model
- Segmentation-mask-based depth for objects
- Configurable inference interval
- Independent of action/object suspicion logic

### Stage 6 (Complete) ✅
- Suspicious-object incident event lifecycle with grace period
- Rolling video buffer (pre/during/post event footage)
- Annotated MP4 incident clip generation
- Factual incident summary generation (template-based)
- Individual identification during events (no false attribution)
- Resend email delivery with video attachment
- Configurable recipient via .env file
- Local incident reports saved as JSON
- Non-blocking: email/clip generation doesn't freeze webcam

### Stage 7 (Planned)
- Person ReID across camera views
- Multi-camera identity association
- Per-person action recognition
- Employee database integration

### Stage 8 (Complete) ✅
- **Web Dashboard & REST API**: Enterprise FastAPI monitoring backend (`src/backend/`) and modern React dashboard (`frontend/`)
- **Dual Input Source Architecture**: Support for both **Live Webcam** and **Uploaded Video** using the single central monitoring and multi-model inference pipeline
- **Uploaded Video Processing**: Frame-by-frame streaming processing with play, pause, seek, and completion summary
- **Video Time Incident Model**: Incident timestamps, evidence clips, DB records, and emails reflect video playback position (`00:03:42 → 00:03:55`) instead of wall-clock time
- **Live Video Streaming**: Low-latency browser MJPEG streaming (`/api/stream/video`) with telemetry HUD
- **Real-Time Telemetry**: WebSocket broadcasting at `/ws/live` for persons, objects, spatial estimates, actions, and threat alerts
- **Persistent Incident Database**: SQLite database at `data/cctv_monitoring.db` with schema migration for video metadata and input source filtering
- **Interactive Incident Timeline**: Chronological event history with multi-field filtering (source, object, person, status, date) and detail modal
- **Evidence Review & Player**: HTML5 video player with HTTP 206 byte-range seeking, playback speeds (0.5x–2x), source badges, and MP4 download
- **System Health Monitoring**: Live operational metrics for CUDA GPU memory, CPU, RAM, stream FPS, native video FPS vs processing FPS, and model matrix

---

## Input Modes: Live Webcam vs Uploaded Video

The web application provides a unified monitoring architecture supporting two input sources:

```
                  ┌── Live Webcam ──────┐
                  │                     │
Input Selection ──┤                     ├── Central Monitoring Engine
                  │                     │
                  └── Uploaded Video ───┘
                                          │
                                          ├── YOLO11m Person Detector + BoT-SORT
                                          ├── SCRFD + ArcFace Recognition
                                          ├── r3d-18 Action Recognition
                                          ├── YOLOE-26L-Seg-PF (Prompt-Free)
                                          ├── UniDepth V2 Spatial Estimation
                                          ├── Incident Engine & Grace Period
                                          ├── Evidence Clip Recording (H.264)
                                          ├── Persistent SQLite Database
                                          └── Resend Email Notifications
```

### 1. Live Webcam Mode
- **How to Start**: Click `Live Webcam` in the Input Source selector, then click `Start Monitoring`.
- **Timestamp Model**: Uses real-time computer wall-clock time (UTC/local).
- **Camera Status**: Displays `CAMERA: ONLINE` with stream FPS and capture resolution.

### 2. Uploaded Video Mode
- **How to Start**:
  1. Click `Upload Video` in the Input Source selector.
  2. Drag and drop a video file into the upload zone, or click `Choose Video`.
  3. The system validates the video via OpenCV, verifies decode readability, and extracts FPS, total duration, frame count, and resolution.
  4. Review the video metadata card and click `Start Analysis`.
- **Supported Formats**: `.mp4`, `.avi`, `.mov`, `.mkv`.
- **File-Size Limitations**: Up to **500 MB** per uploaded video.
- **Where Uploaded Videos Are Stored**: `data/uploaded_videos/{file_id}_{sanitized_filename}`.
- **Where Evidence Is Stored**: `incidents/incident_{id}.mp4` and `incidents/incident_{id}.json`.

### Video Playback & Seeking Controls
When analyzing an uploaded video:
- **Play / Pause**: Click `Pause` or `Resume` anytime. While paused, inference halts and no duplicate incident frames are generated.
- **Timeline Seeking**: Scrub the seek slider to jump to any point in the video. When seeking, temporal action buffers and alert confirmation states are cleanly reset to prevent false incident triggers across skipped portions of the video.
- **Display**: The main monitoring viewport displays the **annotated processed output** with the exact same bounding boxes, identity labels, spatial distances, action classifications, and suspicion overlays as live webcam monitoring.

### Video Timestamp Model
- **Primary Event Time**: All incident timestamps, database fields (`video_time_start`, `video_time_end`), evidence labels, and dashboard displays use the video's internal timeline (e.g., `00:03:42 → 00:03:55`).
- **Duration**: Accurately computed based on video playback seconds (`video_duration`).
- **Wall-Clock Time**: Retained secondarily in records as `start_time` for logging when the analysis was run.

### Email Notifications for Uploaded Video
When a confirmed suspicious object incident occurs during video analysis:
- The incident is recorded, evidence is extracted, and an alert email is dispatched via Resend.
- The email clearly indicates:
  - `Source: Uploaded Video`
  - `Video File: <filename>`
  - `Video Time: 00:03:42 – 00:03:55`
  - `Duration: 13 seconds`
  - `Detected Object: Knife (91.0%)`
  - `Individuals Observed: Shriram`
  - `Attached Video Evidence: incident_clip.mp4`

### Completion Summary
When the video reaches its end:
- Any active incident is automatically finalized using the video's end timestamp.
- Pending evidence clips are rendered and emails sent.
- A summary modal appears detailing:
  - Video filename & duration
  - Total confirmed incidents
  - Detected suspicious objects
  - Observed individuals
  - Evidence clips saved
  - Emails sent

---

## Running the System

You have two independent ways to run the monitoring system:

### 1. New Web Dashboard (Recommended)

Start the FastAPI backend and serve the modern web dashboard:

```bash
python app.py
```

Access the dashboard in any browser:
- **Web Dashboard**: [http://localhost:8000](http://localhost:8000)
- **Interactive API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **System Health JSON**: [http://localhost:8000/api/health](http://localhost:8000/api/health)

Switching between sources:
- Toggle between `Live Webcam` and `Upload Video` directly on the Live Monitor tab.
- Filter the Incident Timeline by `All Sources`, `Live Webcam`, or `Uploaded Video`.

### 2. Original Standalone OpenCV Application

The original OpenCV desktop application is fully preserved and remains runnable via:

```bash
python webcam_demo.py
# or
python scripts/webcam_demo.py
```

Press `q` to quit, `r` to reload the identity gallery.

---

## Data & Storage Locations

| Item | Path | Description |
|------|------|-------------|
| **Incident Database** | `data/cctv_monitoring.db` | Persistent SQLite database storing all incidents, metadata, and reviews |
| **Uploaded Videos** | `data/uploaded_videos/` | Safely stored and sanitized user-uploaded video files |
| **Evidence Clips** | `incidents/*.mp4` | Recorded MP4 video clips captured during confirmed suspicious events |
| **Incident Reports** | `incidents/*.json` | Structured JSON metadata reports for each incident |
| **Monitoring Logs** | `logs/monitoring_sessions_*.json` | Stage 3 person session logs |
| **Face Gallery** | `models/face_gallery/` | Enrolled face identity embeddings and identities |
| **Action Model** | `models/action_model/` | Trained VideoMAE action recognition weights |
