"""
tracker.py
Deep SORT multi-object tracker for CAMARD AI.
Maintains consistent person/object IDs across frames.
"""

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from typing import List, Tuple
from .detector import Detection


class ObjectTracker:
    """
    Wraps Deep SORT to assign stable track IDs to detections.

    Usage:
        tracker = ObjectTracker()
        detections = tracker.update(frame, detections)
    """

    def __init__(self,
                 max_age: int = 30,
                 n_init: int = 3,
                 max_cosine_distance: float = 0.4):
        """
        Args:
            max_age: Frames to keep a lost track alive.
            n_init: Detections needed to confirm a new track.
            max_cosine_distance: Appearance similarity threshold.
        """
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_cosine_distance=max_cosine_distance,
            nn_budget=100,
        )

    def update(self, frame: np.ndarray,
               detections: List[Detection]) -> List[Detection]:
        """
        Update tracker with current detections and assign track IDs.

        Args:
            frame: BGR numpy array.
            detections: Detections from ThreatDetector.

        Returns:
            Same detections list with track_id fields populated
            where the tracker confirmed a track.
        """
        if not detections:
            self.tracker.update_tracks([], frame=frame)
            return detections

        # Build input for Deep SORT: list of ([x,y,w,h], confidence, class)
        raw_detections: List[Tuple] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            w = x2 - x1
            h = y2 - y1
            raw_detections.append(([x1, y1, w, h], det.confidence, det.class_name))

        tracks = self.tracker.update_tracks(raw_detections, frame=frame)

        # Map confirmed tracks back to detections by IoU overlap
        for track in tracks:
            if not track.is_confirmed():
                continue
            tx1, ty1, tx2, ty2 = track.to_ltrb()
            best_iou = 0.3   # minimum IoU to claim a detection
            best_det = None

            for det in detections:
                iou = self._iou([tx1, ty1, tx2, ty2], det.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_det = det

            if best_det is not None:
                best_det.track_id = track.track_id

        return detections

    @staticmethod
    def _iou(boxA: List[float], boxB: List[float]) -> float:
        """Compute Intersection-over-Union of two [x1,y1,x2,y2] boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return 0.0

        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return inter / float(areaA + areaB - inter + 1e-6)
