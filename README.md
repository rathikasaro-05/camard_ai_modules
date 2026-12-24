# CAMARD AI — Context-Aware Multi-Alert Real-time Detection System

> Real-time AI surveillance system that detects 6 types of security incidents using computer vision, pose estimation, and LLM-generated incident reports.

---

## What it detects

| # | Incident | Method | Severity |
|---|----------|--------|----------|
| 1 | **Weapon Presence** | YOLOv11m object detection (knife, scissors, baseball bat) | 🔴 Critical |
| 2 | **Fighting** | MediaPipe Pose — wrist speed > 18 over 4 frames + raised arm | 🟠 High |
| 3 | **Falling** | MediaPipe Pose — spine angle > 50° OR bbox aspect ratio > 1.6 | 🟡 Medium |
| 4 | **Loitering** | DeepSORT dwell timer — same track ID present > 20 seconds | 🟢 Low |
| 5 | **Theft** | Object inventory tracking — object disappears near tracked person | 🟠 High |
| 6 | **Unauthorized Access** | Ray-casting polygon check — person enters user-drawn restricted zone | 🔴 Critical |

---

## System Architecture

```
Webcam
  │
  ▼
YOLOv11m Detector  ──────────────────────────────────┐
  │                                                   │
  ▼                                                   ▼
DeepSORT Tracker                            Object Inventory
  │                                         (theft tracking)
  ▼
MediaPipe Pose Landmarker (Full model)
  │
  ▼
Threat Classifier (6-incident rules + zone check)
  │
  ▼
Risk Assessor (Critical / High / Medium / Low + 0–1 score)
  │
  ▼
Groq LLM Summarizer (Qwen-27B, free tier)
  │
  ▼
Alert (visual banner + beep) + Incident Log (CSV)
```

---

## AI Stack

| Component | Model / Library | Purpose |
|-----------|----------------|---------|
| Object Detection | YOLOv11m (20M params, fine-tuned on COCO128) | Detect persons, weapons, objects |
| Multi-object Tracking | DeepSORT (`deep_sort_realtime`) | Stable track IDs across frames |
| Pose Estimation | MediaPipe Pose Landmarker Full (~30 MB) | 33 body landmarks for fighting/falling |
| LLM Summarization | Groq API — Qwen/qwen3.8-27b (free tier) | Natural language incident reports |
| Zone Detection | Ray-casting algorithm (custom) | Polygon-based restricted area check |
| Risk Scoring | Rule-based assessor (custom) | 0–1 risk score + severity label |

---

## Project Layout

```
camard_ai/
├── ai_modules/
│   ├── detector.py           # YOLOv11 wrapper
│   ├── pose_analyzer.py      # MediaPipe pose (fighting + falling)
│   ├── tracker.py            # DeepSORT multi-object tracker
│   ├── threat_classifier.py  # 6-incident rule engine + zone check
│   ├── risk_assessor.py      # Severity scoring (Critical/High/Medium/Low)
│   ├── llm_summarizer.py     # Groq + rule-based incident summaries
│   ├── pipeline.py           # Full end-to-end pipeline
│   └── video_processor.py    # OpenCV video input
├── api/
│   └── main.py               # FastAPI REST service
├── demo_output/              # Paper-ready screenshots (6 detections + log + LLM report)
├── incident_log/             # CSV incident logs (local only, not pushed)
├── screenshots/              # Webcam incident screenshots (local only, not pushed)
├── tests/
│   └── test_modules.py       # pytest unit tests
├── webcam_test.py            # Live webcam demo
├── test_all_6.py             # Simulate all 6 detections
├── camard_ai_finetune.ipynb  # Colab fine-tuning notebook (Tesla T4)
├── requirements.txt
└── .env.example
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy environment file
cp .env.example .env

# 3. Add your free Groq API key (get one at console.groq.com — no payment needed)
# Edit .env:  GROQ_API_KEY=gsk_...
```

---

## Run the Live Webcam Demo

```bash
# Without LLM (rule-based summaries, fully offline)
python webcam_test.py

# With LLM summaries (free Groq API)
# Windows PowerShell:
$env:GROQ_API_KEY = "gsk_your_key_here"
python webcam_test.py
```

**Controls inside the webcam window:**

| Key | Action |
|-----|--------|
| `Z` | Draw restricted zone (click 4 corners, then press Enter) |
| `Q` | Quit |

---

## Run All 6 Detections (Headless Test)

```bash
python test_all_6.py
```

Simulates all 6 incident types and prints real LLM summaries. No webcam needed.

---

## Run the FastAPI Server (for Spring Boot integration)

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/analyze/frame` | POST | Multipart JPEG upload |
| `/analyze/frame/base64` | POST | JSON with base64 image |

---

## Incident Log Schema

Each detected incident is appended to `incident_log/incident_log.csv`:

```
timestamp | camera_id | incident_type | severity | risk_score | confidence | person_track_id | weapon_detected | details | screenshot_file
```

---

## LLM Report Example

Real output from Groq (Qwen-27B, free tier):

> *"A critical security incident was flagged at the webcam location. A knife was detected with 77% confidence. The system assigned a risk score of 0.93. Immediate security response is recommended."*

---

## Demo Screenshots

All 6 detection types + incident log + LLM report are in `demo_output/`.

| File | Shows |
|------|-------|
| `detection_weapon.png` | Knife/scissors detected with bounding box |
| `detection_fighting.png` | Raised wrist + fighting pose detected |
| `detection_falling.png` | Spine angle > 50° — fall detected |
| `detection_loitering.png` | Person dwell > 20s — loitering alert |
| `detection_theft.png` | Object disappeared near person |
| `detection_unauthorized_access.png` | Person inside restricted zone |
| `incident_log_demo.png` | Sample incident log table |
| `llm_report_demo.png` | Real Groq LLM summary output |

---

## Requirements

- Python 3.10+
- Windows / Linux / macOS
- Webcam (for live demo)
- Groq API key (free at [console.groq.com](https://console.groq.com)) — optional

---

## Related Repositories

- **Frontend (React + Vite):** [github.com/priyadharshinimanikandan25-art/Camard-AI](https://github.com/priyadharshinimanikandan25-art/Camard-AI)

---

## Paper

This system was developed as part of an IEEE research paper on context-aware real-time surveillance using multi-modal AI.
