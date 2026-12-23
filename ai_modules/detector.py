"""
detector.py
YOLOv11 object detection module for CAMARD AI.
Detects persons, weapons, and other relevant objects in each frame.
"""

import numpy as np
from ultralytics import YOLO
from dataclasses import dataclass, field
from typing import List, Optional


# Class names considered weapons or dangerous objects
WEAPON_CLASS_NAMES = {
    "knife", "gun", "pistol", "rifle", "weapon", "sword", "scissors"
}

# COCO person class ID
PERSON_CLASS_ID = 0


@dataclass
class Detection:
    """Single detection result from YOLOv11."""
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]        # [x1, y1, x2, y2] in pixels
    is_person: bool = False
    is_weapon: bool = False
    track_id: Optional[int] = None   # filled by tracker later


class ThreatDetector:
    """
    Wraps YOLOv11 for CAMARD AI.

    Usage:
        detector = ThreatDetector()
        detections = detector.detect(frame)
    """

    def __init__(self, model_path: str = "yolo11n.pt", confidence: float = 0.4):
        """
        Args:
            model_path: Path to YOLOv11 weights. 'yolo11n.pt' auto-downloads
                        the nano model on first run.
            confidence: Minimum confidence threshold (0–1).
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.class_names: dict = self.model.names

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run YOLOv11 on a single BGR frame and return detections.

        Args:
            frame: BGR numpy array from OpenCV.

        Returns:
            List of Detection objects.
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        detections: List[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = self.class_names.get(cls_id, "unknown").lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                det = Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=[x1, y1, x2, y2],
                    is_person=(cls_id == PERSON_CLASS_ID),
                    is_weapon=(cls_name in WEAPON_CLASS_NAMES),
                )
                detections.append(det)

        return detections

    def get_persons(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections to persons only."""
        return [d for d in detections if d.is_person]

    def get_weapons(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections to weapons only."""
        return [d for d in detections if d.is_weapon]

    def annotate_frame(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        Draw bounding boxes and labels on a copy of the frame.
        """
        import cv2
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = (0, 0, 255) if det.is_weapon else (0, 255, 0)
            label = f"{det.class_name} {det.confidence:.2f}"
            if det.track_id is not None:
                label = f"ID:{det.track_id} {label}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return annotated
