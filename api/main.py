"""
api/main.py
FastAPI REST service for CAMARD AI.
Exposes endpoints the Spring Boot backend calls to process frames
and receive incident + risk + summary results.

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import io
import base64
import time
import numpy as np
import cv2
from typing import Optional, List

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import AI modules
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ai_modules.detector import ThreatDetector
from ai_modules.tracker import ObjectTracker
from ai_modules.pose_analyzer import PoseAnalyzer
from ai_modules.threat_classifier import ThreatClassifier
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

# ------------------------------------------------------------------ #
# App setup
# ------------------------------------------------------------------ #

app = FastAPI(
    title="CAMARD AI",
    description="AI-based smart surveillance detection service",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Tighten to your Spring Boot host in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------ #
# Shared model instances (loaded once at startup)
# ------------------------------------------------------------------ #

_detector: Optional[ThreatDetector] = None
_tracker: Optional[ObjectTracker] = None
_pose: Optional[PoseAnalyzer] = None
_classifier: Optional[ThreatClassifier] = None
_assessor: Optional[RiskAssessor] = None
_summarizer: Optional[LLMSummarizer] = None


@app.on_event("startup")
async def startup():
    global _detector, _tracker, _pose, _classifier, _assessor, _summarizer
    _detector = ThreatDetector()
    _tracker = ObjectTracker()
    _pose = PoseAnalyzer()
    _classifier = ThreatClassifier()
    _assessor = RiskAssessor()
    _summarizer = LLMSummarizer()


# ------------------------------------------------------------------ #
# Request / Response models
# ------------------------------------------------------------------ #

class IncidentOut(BaseModel):
    incident_type: str
    confidence: float
    track_ids: List[int]
    location: Optional[str]
    timestamp: float
    details: dict
    severity: str
    risk_score: float
    summary: str


class FrameAnalysisResponse(BaseModel):
    camera_id: str
    frame_index: int
    timestamp: float
    processing_ms: float
    incident_count: int
    incidents: List[IncidentOut]
    annotated_frame_b64: Optional[str] = None  # base64-encoded JPEG


# ------------------------------------------------------------------ #
# Endpoints
# ------------------------------------------------------------------ #

@app.get("/health")
def health():
    """Health check used by Spring Boot to verify service availability."""
    return {"status": "ok", "service": "CAMARD AI"}


@app.post("/analyze/frame", response_model=FrameAnalysisResponse)
async def analyze_frame(
    file: UploadFile = File(...),
    camera_id: str = Form(default="camera_01"),
    frame_index: int = Form(default=0),
    return_annotated: bool = Form(default=False),
    restricted_zones_json: str = Form(default="[]"),
):
    """
    Analyze a single JPEG/PNG frame and return all detected incidents.

    - **file**: Image file (JPEG or PNG).
    - **camera_id**: Camera identifier label.
    - **frame_index**: Frame sequence number.
    - **return_annotated**: If true, include base64-encoded annotated image.
    - **restricted_zones_json**: JSON list of zone dicts for unauthorized-access detection.
    """
    import json

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    try:
        restricted_zones = json.loads(restricted_zones_json)
    except Exception:
        restricted_zones = []

    t0 = time.time()

    # Update classifier camera id and zones if needed
    _classifier.camera_id = camera_id
    _classifier.restricted_zones = restricted_zones

    # Run pipeline
    detections = _detector.detect(frame)
    detections = _tracker.update(frame, detections)
    persons = _detector.get_persons(detections)
    poses = _pose.analyze(frame, persons)
    h, w = frame.shape[:2]
    incidents = _classifier.classify(detections, poses, (h, w))
    risk_results = _assessor.assess(incidents)
    summaries = _summarizer.summarize_batch(risk_results)

    processing_ms = round((time.time() - t0) * 1000, 1)

    # Build output
    incidents_out = []
    for rr, summary_dict in zip(risk_results, summaries):
        inc = rr.incident
        incidents_out.append(IncidentOut(
            incident_type=inc.incident_type,
            confidence=round(inc.confidence, 3),
            track_ids=inc.track_ids,
            location=inc.location or camera_id,
            timestamp=inc.timestamp,
            details=inc.details,
            severity=rr.severity,
            risk_score=rr.score,
            summary=summary_dict["summary"],
        ))

    annotated_b64 = None
    if return_annotated:
        annotated = _detector.annotate_frame(frame, detections)
        _, buf = cv2.imencode(".jpg", annotated)
        annotated_b64 = base64.b64encode(buf).decode("utf-8")

    return FrameAnalysisResponse(
        camera_id=camera_id,
        frame_index=frame_index,
        timestamp=time.time(),
        processing_ms=processing_ms,
        incident_count=len(incidents_out),
        incidents=incidents_out,
        annotated_frame_b64=annotated_b64,
    )


@app.post("/analyze/frame/base64", response_model=FrameAnalysisResponse)
async def analyze_frame_base64(payload: dict):
    """
    Analyze a frame provided as a base64-encoded string.
    Payload: { "image_b64": "...", "camera_id": "cam_01", "frame_index": 0 }
    Useful when Spring Boot sends frames without multipart.
    """
    import json

    image_b64 = payload.get("image_b64", "")
    camera_id = payload.get("camera_id", "camera_01")
    frame_index = payload.get("frame_index", 0)
    restricted_zones = payload.get("restricted_zones", [])
    return_annotated = payload.get("return_annotated", False)

    try:
        img_bytes = base64.b64decode(image_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image.")

    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Cannot decode image.")

    # Reuse main logic by calling the same processing steps
    _classifier.camera_id = camera_id
    _classifier.restricted_zones = restricted_zones

    t0 = time.time()
    detections = _detector.detect(frame)
    detections = _tracker.update(frame, detections)
    persons = _detector.get_persons(detections)
    poses = _pose.analyze(frame, persons)
    h, w = frame.shape[:2]
    incidents = _classifier.classify(detections, poses, (h, w))
    risk_results = _assessor.assess(incidents)
    summaries = _summarizer.summarize_batch(risk_results)
    processing_ms = round((time.time() - t0) * 1000, 1)

    incidents_out = []
    for rr, sd in zip(risk_results, summaries):
        inc = rr.incident
        incidents_out.append(IncidentOut(
            incident_type=inc.incident_type,
            confidence=round(inc.confidence, 3),
            track_ids=inc.track_ids,
            location=inc.location or camera_id,
            timestamp=inc.timestamp,
            details=inc.details,
            severity=rr.severity,
            risk_score=rr.score,
            summary=sd["summary"],
        ))

    annotated_b64 = None
    if return_annotated:
        annotated = _detector.annotate_frame(frame, detections)
        _, buf = cv2.imencode(".jpg", annotated)
        annotated_b64 = base64.b64encode(buf).decode("utf-8")

    return FrameAnalysisResponse(
        camera_id=camera_id,
        frame_index=frame_index,
        timestamp=time.time(),
        processing_ms=processing_ms,
        incident_count=len(incidents_out),
        incidents=incidents_out,
        annotated_frame_b64=annotated_b64,
    )
