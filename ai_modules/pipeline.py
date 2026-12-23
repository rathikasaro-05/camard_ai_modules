"""
pipeline.py
Main CAMARD AI processing pipeline.
Connects VideoProcessor -> ThreatDetector -> ObjectTracker ->
PoseAnalyzer -> ThreatClassifier -> RiskAssessor -> LLMSummarizer.

Usage:
    pipeline = CamardPipeline(camera_source=0, camera_id="cam_01")
    for result in pipeline.run():
        # result is a dict with incidents, risk results, and summaries
        print(result)
"""

from typing import Generator, Optional, List
import time

from .video_processor import VideoProcessor
from .detector import ThreatDetector
from .tracker import ObjectTracker
from .pose_analyzer import PoseAnalyzer
from .threat_classifier import ThreatClassifier
from .risk_assessor import RiskAssessor
from .llm_summarizer import LLMSummarizer


class CamardPipeline:
    """
    Full end-to-end CAMARD AI pipeline for a single camera stream.

    Args:
        camera_source: int (webcam) or str (RTSP/IP/file URL).
        camera_id: Label for incidents from this camera.
        yolo_model: YOLOv11 weights path (default downloads nano model).
        yolo_conf: Detection confidence threshold.
        restricted_zones: List of dicts {'name': str, 'polygon': [(x,y),...]}
        loitering_seconds: Dwell time before loitering alert fires.
        openai_api_key: Optional; enables LLM summaries.
        display: Show annotated frames with cv2.imshow (desktop only).
        skip_frames: Skip N frames between detections (speeds up processing).
    """

    def __init__(
        self,
        camera_source=0,
        camera_id: str = "camera_01",
        yolo_model: str = "yolo11n.pt",
        yolo_conf: float = 0.4,
        restricted_zones: Optional[list] = None,
        loitering_seconds: float = 30.0,
        openai_api_key: Optional[str] = None,
        display: bool = False,
        skip_frames: int = 1,
        save_screenshots: bool = True,
        screenshot_dir: str = "screenshots",
    ):
        import os
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key

        self.camera_id = camera_id
        self.display = display
        self.save_screenshots = save_screenshots
        self.screenshot_dir = screenshot_dir

        if save_screenshots:
            os.makedirs(screenshot_dir, exist_ok=True)

        self.video = VideoProcessor(
            source=camera_source,
            camera_id=camera_id,
            skip_frames=skip_frames,
        )
        self.detector = ThreatDetector(model_path=yolo_model, confidence=yolo_conf)
        self.tracker = ObjectTracker()
        self.pose = PoseAnalyzer()
        self.classifier = ThreatClassifier(
            camera_id=camera_id,
            restricted_zones=restricted_zones or [],
            loitering_seconds=loitering_seconds,
        )
        self.assessor = RiskAssessor()
        self.summarizer = LLMSummarizer()

    def run(self) -> Generator[dict, None, None]:
        """
        Open the camera and yield one result dict per frame.
        Result dict keys:
            frame_index, camera_id, timestamp,
            detections, poses, incidents, risk_results, summaries,
            annotated_frame (if display=False, still returned for API use)
        """
        import cv2
        with self.video:
            for frame, meta in self.video.frames():
                result = self._process_frame(frame, meta)

                if self.display:
                    cv2.imshow(f"CAMARD AI - {self.camera_id}", result["annotated_frame"])
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                # Print alert to console when incident detected
                for s in result["summaries"]:
                    print(f"[ALERT] {s['severity']} | {s['summary']}")
                if result["screenshot_path"]:
                    print(f"[SCREENSHOT] Saved: {result['screenshot_path']}")

                yield result

        if self.display:
            cv2.destroyAllWindows()

    def process_frame(self, frame, camera_id: Optional[str] = None) -> dict:
        """
        Process a single pre-read frame (useful for API integration).

        Args:
            frame: BGR numpy array.
            camera_id: Override camera label.

        Returns:
            Result dict (same schema as run() yields).
        """
        meta = {
            "camera_id": camera_id or self.camera_id,
            "frame_index": 0,
            "original_shape": frame.shape,
        }
        return self._process_frame(frame, meta)

    # ------------------------------------------------------------------ #
    # Private
    # ------------------------------------------------------------------ #

    def _process_frame(self, frame, meta: dict) -> dict:
        t0 = time.time()

        # 1. Detect objects
        detections = self.detector.detect(frame)

        # 2. Track across frames
        detections = self.tracker.update(frame, detections)

        # 3. Pose analysis on persons
        persons = self.detector.get_persons(detections)
        poses = self.pose.analyze(frame, persons)

        # 4. Classify threats
        h, w = frame.shape[:2]
        incidents = self.classifier.classify(detections, poses, (h, w))

        # 5. Risk assessment
        risk_results = self.assessor.assess(incidents)

        # 6. LLM summaries (only for new incidents)
        summaries = self.summarizer.summarize_batch(risk_results)

        # 7. Annotate frame
        annotated = self.detector.annotate_frame(frame, detections)

        # 8. Auto-screenshot when any incident is detected
        screenshot_path = None
        if self.save_screenshots and incidents:
            import cv2, os
            ts = time.strftime("%Y%m%d_%H%M%S")
            types = "_".join({i.incident_type for i in incidents})
            fname = f"{self.camera_id}_{ts}_{types}_frame{meta['frame_index']}.jpg"
            screenshot_path = os.path.join(self.screenshot_dir, fname)
            cv2.imwrite(screenshot_path, annotated)

        return {
            "frame_index": meta["frame_index"],
            "camera_id": meta["camera_id"],
            "timestamp": time.time(),
            "processing_ms": round((time.time() - t0) * 1000, 1),
            "detections": detections,
            "poses": poses,
            "incidents": incidents,
            "risk_results": risk_results,
            "summaries": summaries,
            "annotated_frame": annotated,
            "screenshot_path": screenshot_path,   # None if no incident
        }
