# 🪐 HandAR Vision — Hand Tracking + AR Planets + Object Detection

> Real-time augmented reality using two hands, MediaPipe, YOLOv8 and Matplotlib 3D.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-green)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-red)
![OpenCV](https://img.shields.io/badge/OpenCV-4.6%2B-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Deep Learning Pipeline](#deep-learning-pipeline)
- [Installation](#installation)
- [Usage](#usage)
- [Controls](#controls)
- [Planets Guide](#planets-guide)
- [Object Recognition](#object-recognition)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)

---

## Overview

**HandAR Vision** is an augmented reality system that combines:

- **Computer vision** (MediaPipe) to track 21 landmarks per hand in 3D
- **Deep learning** (YOLOv8) to recognize everyday objects in real time  
- **AR rendering** (OpenCV) to project planets directly onto the camera feed
- **3D visualization** (Matplotlib) to display the hand skeleton and solar system

Two hands working together create interactive AR planets between the fingertips.
YOLO identifies objects you pick up and labels them in Spanish.

---

## Features

| Feature | Description |
|---|---|
| 🖐️ **Dual hand tracking** | Detects both hands simultaneously with 21 landmarks each |
| 🌈 **Inter-finger lines** | Rainbow-colored lines connecting matching fingertips between hands |
| 🪐 **AR Planets** | 9 planets rendered with texture directly over the camera feed |
| 🌍 **Earth textures** | Oceans, green continents, polar ice caps |
| 🪐 **Saturn/Uranus rings** | 3D-perspective rings (behind and in front of the sphere) |
| ☀️ **Sun glow** | Multi-layer diffuse halo around the Sun |
| 🔭 **Animated Solar System** | All 9 planets orbiting in real time (Matplotlib 3D) |
| 📦 **Object detection** | YOLOv8n recognizes 80 COCO categories in Spanish |
| ✋ **"Holding" detection** | Highlights when your hand is near a detected object |
| ✏️ **3D trail drawing** | Draw orange trails in 3D space with one raised index finger |

---

## Architecture

The architecture diagrams are auto-generated in the `docs/` folder.  
Run:

```bash
python generate_diagrams.py
```

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        HandAR Vision                            │
│                                                                 │
│  ┌──────────┐    ┌─────────────┐    ┌──────────────────────┐   │
│  │  Webcam  │───▶│   Thread B  │───▶│     Thread A (Main)  │   │
│  │ (OpenCV) │    │  (Camera)   │    │   (Matplotlib 3D)    │   │
│  └──────────┘    └──────┬──────┘    └──────────────────────┘   │
│                         │                                       │
│              ┌──────────┴──────────┐                           │
│              ▼                     ▼                           │
│     ┌────────────────┐   ┌──────────────────┐                  │
│     │  MediaPipe     │   │   YOLOv8n        │                  │
│     │  HandLandmarker│   │  (every 4 frames)│                  │
│     │  Tasks API     │   │  80 COCO classes │                  │
│     └────────┬───────┘   └────────┬─────────┘                  │
│              │                    │                            │
│              ▼                    ▼                            │
│     ┌────────────────┐   ┌──────────────────┐                  │
│     │  21 Landmarks  │   │  Bounding Boxes  │                  │
│     │  per hand      │   │  + Labels (ES)   │                  │
│     │  (world 3D)    │   │  + "Holding" det.│                  │
│     └────────┬───────┘   └────────┬─────────┘                  │
│              │                    │                            │
│              └──────────┬─────────┘                            │
│                         ▼                                       │
│              ┌─────────────────────┐                           │
│              │   AppState (Lock)   │  ← Thread-safe shared     │
│              │  hands / trail /    │    state via Lock()       │
│              │  planet / detections│                           │
│              └──────────┬──────────┘                           │
│                         │                                       │
│              ┌──────────┴──────────┐                           │
│              ▼                     ▼                           │
│     ┌────────────────┐   ┌──────────────────┐                  │
│     │  AR Overlay    │   │  Matplotlib 3D   │                  │
│     │  (OpenCV BGR)  │   │  Skeleton +      │                  │
│     │  Planet texture│   │  Solar System    │                  │
│     │  + YOLO boxes  │   │  + 3D Trail      │                  │
│     └────────────────┘   └──────────────────┘                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Deep Learning Pipeline

### 1. Hand Landmark Detection — MediaPipe Tasks API

```
Frame (BGR)
    │
    ▼ cv2.cvtColor → RGB
    │
    ▼ mp.Image (SRGB)
    │
    ▼ HandLandmarker.detect_for_video(frame, timestamp_ms)
    │
    ├─▶ hand_landmarks       → NormalizedLandmark × 21  [x,y ∈ [0,1]]
    │                          (image coordinates)
    │
    └─▶ hand_world_landmarks → Landmark × 21  [x,y,z in meters]
                               (metric 3D coordinates, wrist-centered)
```

**Model:** `hand_landmarker.task` — TFLite float16, XNNPACK accelerated  
**Architecture:** BlazePalm detector → Hand Landmark model (CNN)  
**Output:** 21 keypoints in image space + metric 3D world space

```
Hand landmarks:
     4   3   2   1   0  ← Thumb
     8   7   6   5      ← Index
    12  11  10   9      ← Middle
    16  15  14  13      ← Ring
    20  19  18  17      ← Pinky
```

### 2. Object Detection — YOLOv8n

```
Frame (BGR)
    │
    ▼ YOLO('yolov8n.pt')(frame, conf=0.38)
    │
    ▼ Per detection:
      ├─▶ xyxy   → bounding box corners (pixels)
      ├─▶ conf   → confidence score [0–1]
      └─▶ cls    → COCO class index → Spanish label

    ▼ Hand proximity check:
      └─▶ wrist landmark [9] inside bbox + margin
          → "Sosteniendo: <object>"
```

**Model:** YOLOv8n — 3.2M parameters, ~6 MB  
**Architecture:** CSPDarknet backbone → PAN neck → Decoupled head  
**Dataset:** COCO 2017 (80 classes, 118k images)  
**Inference:** Every 4 frames (~10 fps effective at 40 fps camera)

### 3. Gesture Recognition — Rule-based

```
Index raised?  →  tip[8].y < pip[6].y  (image y-axis: 0=top)

Both indices raised (2 hands)?
    → midpoint = (tip0 + tip1) / 2
    → radius   = ||tip1 - tip0|| / 2.5
    → AR planet centered at midpoint
```

### 4. AR Rendering Pipeline — OpenCV

```
Frame
    │
    ├─1─▶ YOLO bounding boxes + labels
    ├─2─▶ Inter-finger rainbow lines
    ├─3─▶ Hand skeletons (21 pts + connections)
    ├─4─▶ Planet AR overlay:
    │       ├─ Rings (back layer)
    │       ├─ Circular mask
    │       ├─ Base color fill
    │       ├─ Texture (Earth/Jupiter/Mars/Mercury)
    │       ├─ Highlight (top-left) + Shadow (bottom-right)
    │       └─ Rings (front layer)  ← depth illusion
    └─5─▶ HUD (planet name, hand count, YOLO status)
```

---

## Installation

### Requirements

- Python 3.8+
- Webcam

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/CarlosRamirezA/HandAR-Vision.git
cd HandAR-Vision

# 2. (Recommended) Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install mediapipe opencv-python matplotlib numpy ultralytics

# 4. Run
python hand_tracking_3d.py
```

### First run

On first execution the program downloads:
- `hand_landmarker.task` — ~8 MB (MediaPipe model)
- `yolov8n.pt` — ~6 MB (YOLOv8 model)

Both are saved locally; subsequent runs start instantly.

---

## Usage

### Basic workflow

```
1. Launch the program
2. Show your hand(s) to the webcam
3. Press 1-9 to choose a planet
4. Raise BOTH index fingers (2 hands) → planet appears between your fingertips
5. Separate / bring together your hands → resize the planet
6. Press 0 for the animated Solar System (Matplotlib window)
7. Pick up an object → YOLO labels it in Spanish
```

---

## Controls

| Key | Action |
|-----|--------|
| `1` | Mercurio |
| `2` | Venus |
| `3` | Tierra *(default)* |
| `4` | Marte |
| `5` | Júpiter |
| `6` | Saturno *(with rings)* |
| `7` | Urano *(with tilted rings)* |
| `8` | Neptuno |
| `9` | Sol *(with glow)* |
| `0` | Sistema Solar animado |
| `C` | Clear 3D trail |
| `Q` / `ESC` | Quit |

---

## Planets Guide

| Planet | Texture features | Ring |
|--------|-----------------|------|
| Mercurio | Craters (grey dots) | ✗ |
| Venus | Solid amber | ✗ |
| Tierra | Blue ocean + green continents + polar caps | ✗ |
| Marte | Red + dark craters + polar cap | ✗ |
| Júpiter | Orange bands (12 horizontal stripes) | ✗ |
| Saturno | Yellow + flat rings (front/back depth) | ✓ |
| Urano | Cyan + vertical rings | ✓ |
| Neptuno | Deep blue | ✗ |
| Sol | Bright yellow + 3-layer glow halo | ✗ |

---

## Object Recognition

YOLOv8n detects **80 COCO object categories**, labeled in Spanish:

| English | Español |
|---------|---------|
| cup | Taza/Vaso |
| cell phone | Móvil |
| book | Libro |
| bottle | Botella |
| laptop | Portátil |
| keyboard | Teclado |
| chair | Silla |
| person | Persona |
| scissors | Tijeras |
| clock | Reloj |
| ... | *(75+ more)* |

When a hand landmark (wrist) is within 35 px of a bounding box, the label
changes to **"Sosteniendo: \<object\>"** in orange.

---

## Project Structure

```
HandAR-Vision/
├── hand_tracking_3d.py      ← Main program
├── generate_diagrams.py     ← Generates architecture PNG diagrams
├── README.md                ← This file
├── docs/
│   ├── architecture_overview.png
│   ├── deep_learning_pipeline.png
│   ├── ar_rendering_pipeline.png
│   └── hand_landmarks.png
├── hand_landmarker.task     ← Downloaded on first run
└── yolov8n.pt               ← Downloaded on first run
```

---

## Technical Details

### Threading model

```
Main Thread (T-A)                 Daemon Thread (T-B)
──────────────────                ──────────────────
plt.ion() loop                    cv2.VideoCapture loop
Matplotlib 3D render              MediaPipe inference
~40 fps (plt.pause 25ms)          YOLO inference (÷4)
                                  AR overlay render
         ◄────── AppState (threading.Lock) ──────►
```

### Why world landmarks?

MediaPipe provides two types:
- `hand_landmarks` — normalized [0,1] image coordinates
- `hand_world_landmarks` — **metric 3D** coordinates (meters, wrist-centered)

The 3D visualization uses world landmarks for accurate spatial representation.
The AR overlay uses normalized landmarks converted to pixel coordinates.

### AR depth illusion (rings)

Rings are drawn in two passes:
1. **Back pass** (`front=False`) — arcs behind the planet sphere (180°–360°)
2. Planet sphere rendered on top
3. **Front pass** (`front=True`) — arcs in front (0°–180°)

This creates a convincing 3D ring-planet intersection without true 3D projection.

---

## License

MIT License — free to use, modify and distribute.

---

*Built with ❤️ using MediaPipe, YOLOv8, OpenCV and Matplotlib.*
