# CAMARD AI – Python AI Modules

Smart surveillance system AI backend for the CAMARD AI project.

## What it detects

| # | Incident | Method |
|---|----------|--------|
| 1 | Fighting | MediaPipe pose (wrist speed + raised arms) |
| 2 | Falling | MediaPipe pose (spine angle > 60°) |
| 3 | Weapon presence | YOLOv11 object detection |
| 4 | Loitering | Deep SORT track dwell time |
| 5 | Theft | Object disappearance near tracked person |
| 6 | Unauthorized access | Virtual geofence (polygon) |

## Stack

- **YOLOv11** (ultralytics) – object detection
- **MediaPipe** – human pose landmarks
- **Deep SORT** – multi-object tracking
- **FastAPI** – REST API for Spring Boot
- **OpenAI** (optional) – LLM incident summaries

## Project layout

```
camard_ai/
├── ai_modules/
│   ├── detector.py          # YOLOv11 wrapper
│   ├── pose_analyzer.py     # MediaPipe pose analysis
│   ├── tracker.py           # Deep SORT tracker
│   ├── threat_classifier.py # 6-incident classifier
│   ├── risk_assessor.py     # Low/Medium/High/Critical
│   ├── llm_summarizer.py    # LLM + rule-based summaries
│   ├── pipeline.py          # Full end-to-end pipeline
│   └── video_processor.py   # OpenCV video input
├── api/
│   └── main.py              # FastAPI service
├── tests/
│   └── test_modules.py      # pytest unit tests
├── requirements.txt
└── .env.example
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env – add OPENAI_API_KEY if you want LLM summaries
```

## Run the API server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

The Spring Boot backend should POST frames to:
- `POST /analyze/frame` – multipart JPEG upload
- `POST /analyze/frame/base64` – JSON with base64 image

Health check: `GET /health`

## Run tests

```bash
python -m pytest tests/ -v
```

## Use pipeline directly (desktop/script)

```python
from ai_modules.pipeline import CamardPipeline

pipeline = CamardPipeline(
    camera_source=0,           # webcam; or "rtsp://..." for IP cam
    camera_id="entrance_cam",
    restricted_zones=[
        {"name": "server_room", "polygon": [(100,100),(400,100),(400,300),(100,300)]}
    ],
    display=True,              # show live annotated window
)

for result in pipeline.run():
    for summary in result["summaries"]:
        if summary["severity"] in ("High", "Critical"):
            print(summary["summary"])
```

## Spring Boot integration

Send a frame every N seconds:

```java
// POST to http://localhost:8000/analyze/frame/base64
Map<String, Object> payload = new HashMap<>();
payload.put("image_b64", Base64.getEncoder().encodeToString(frameBytes));
payload.put("camera_id", "cam_01");
payload.put("frame_index", frameIndex);
// Parse JSON response – incidents[].severity, incidents[].summary
```

## Severity levels

| Level | Trigger |
|-------|---------|
| **Critical** | Weapon present; high-value zone breach |
| **High** | Fighting, theft, unauthorized access |
| **Medium** | Falling person |
| **Low** | Loitering |
