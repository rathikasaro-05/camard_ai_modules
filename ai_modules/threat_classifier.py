"""
threat_classifier.py
Combines YOLO detections, MediaPipe pose results, and Deep SORT tracks
to classify all six incident types defined in the CAMARD AI paper:

  1. Fighting
  2. Falling
  3. Weapon presence
  4. Loitering
  5. Theft
  6. Unauthorized access
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from .detector import Detection
from .pose_analyzer import PoseLandmarks


# ------------------------------------------------------------------ #
# Data classes
# ------------------------------------------------------------------ #

@dataclass
class Incident:
    """A single detected incident."""
    incident_type: str                 # one of the six types
    confidence: float                  # 0.0 – 1.0
    track_ids: List[int] = field(default_factory=list)
    location: Optional[str] = None    # camera / zone name
    timestamp: float = field(default_factory=time.time)
    details: dict = field(default_factory=dict)


# ------------------------------------------------------------------ #
# Per-track state used internally
# ------------------------------------------------------------------ #

@dataclass
class _TrackState:
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    zone: Optional[str] = None
    # For theft: objects seen near this person
    objects_near: List[str] = field(default_factory=list)
    # For fighting: consecutive frames with fighting pose
    fight_frames: int = 0


class ThreatClassifier:
    """
    Stateful classifier that accumulates per-track history and fires
    incidents when thresholds are crossed.

    Usage:
        clf = ThreatClassifier(camera_id="cam_01", restricted_zones=[...])
        incidents = clf.classify(detections, poses, frame_shape)
    """

    def __init__(
        self,
        camera_id: str = "camera_01",
        loitering_seconds: float = 30.0,
        fight_frame_threshold: int = 5,
        restricted_zones: Optional[List[dict]] = None,
    ):
        """
        Args:
            camera_id: Identifier passed into every Incident.
            loitering_seconds: Seconds in one zone to trigger loitering.
            fight_frame_threshold: Consecutive fighting-pose frames needed.
            restricted_zones: List of dicts with keys:
                {'name': str, 'polygon': [(x,y), ...]} in pixel coords,
                or None to disable unauthorized-access detection.
        """
        self.camera_id = camera_id
        self.loitering_seconds = loitering_seconds
        self.fight_frame_threshold = fight_frame_threshold
        self.restricted_zones: List[dict] = restricted_zones or []
        self._track_states: Dict[int, _TrackState] = {}

        # Object inventory per track: {track_id: set of class_names near them}
        self._object_inventory: Dict[int, set] = {}

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def classify(
        self,
        detections: List[Detection],
        poses: List[PoseLandmarks],
        frame_shape: Tuple[int, int],   # (height, width)
    ) -> List[Incident]:
        """
        Run all six classifiers and return any new incidents.

        Args:
            detections: Output of ThreatDetector (with track IDs).
            poses: Output of PoseAnalyzer.
            frame_shape: (H, W) of the current frame.

        Returns:
            List of Incident objects (may be empty).
        """
        incidents: List[Incident] = []
        now = time.time()

        # Build quick look-ups
        pose_by_id: Dict[int, PoseLandmarks] = {
            p.track_id: p for p in poses if p.track_id is not None
        }
        persons = [d for d in detections if d.is_person and d.track_id is not None]
        weapons = [d for d in detections if d.is_weapon]
        non_persons = [d for d in detections if not d.is_person]

        # Update track states
        for det in persons:
            tid = det.track_id
            if tid not in self._track_states:
                self._track_states[tid] = _TrackState()
            self._track_states[tid].last_seen = now
            if tid not in self._object_inventory:
                self._object_inventory[tid] = set()

        # ---- 1. WEAPON PRESENCE ----------------------------------------
        for w in weapons:
            inc = Incident(
                incident_type="weapon_presence",
                confidence=w.confidence,
                location=self.camera_id,
                details={"weapon_class": w.class_name, "bbox": w.bbox},
            )
            incidents.append(inc)

        # ---- 2. FALLING & 3. FIGHTING ----------------------------------
        for pose in poses:
            tid = pose.track_id

            if pose.is_fallen:
                incidents.append(Incident(
                    incident_type="falling",
                    confidence=min(1.0, pose.spine_angle / 90.0),
                    track_ids=[tid] if tid else [],
                    location=self.camera_id,
                    details={"spine_angle": round(pose.spine_angle, 1)},
                ))

            if pose.is_fighting_pose and tid is not None:
                state = self._track_states.get(tid)
                if state:
                    state.fight_frames += 1
                    if state.fight_frames >= self.fight_frame_threshold:
                        state.fight_frames = 0   # reset after firing
                        incidents.append(Incident(
                            incident_type="fighting",
                            confidence=min(1.0, pose.wrist_speed / 60.0),
                            track_ids=[tid],
                            location=self.camera_id,
                            details={"wrist_speed": round(pose.wrist_speed, 1)},
                        ))
            elif tid is not None and tid in self._track_states:
                self._track_states[tid].fight_frames = max(
                    0, self._track_states[tid].fight_frames - 1
                )

        # ---- 4. LOITERING ----------------------------------------------
        for det in persons:
            tid = det.track_id
            state = self._track_states[tid]
            dwell = now - state.first_seen
            if dwell >= self.loitering_seconds:
                incidents.append(Incident(
                    incident_type="loitering",
                    confidence=min(1.0, dwell / (self.loitering_seconds * 3)),
                    track_ids=[tid],
                    location=self.camera_id,
                    details={"dwell_seconds": round(dwell, 1)},
                ))
                # Reset so it doesn't fire every frame
                state.first_seen = now

        # ---- 5. THEFT --------------------------------------------------
        # Heuristic: a tracked person was near an object in a previous frame
        # and that object class disappears from detections while the person remains.
        current_non_person_classes = {d.class_name for d in non_persons}
        for det in persons:
            tid = det.track_id
            prev_objects = self._object_inventory.get(tid, set())
            # Update inventory with objects close to this person
            nearby = self._objects_near_person(det.bbox, non_persons, threshold=0.25, frame_shape=frame_shape)
            self._object_inventory[tid] = nearby
            # Objects that were near before but are gone now
            stolen = prev_objects - current_non_person_classes - nearby
            if stolen:
                incidents.append(Incident(
                    incident_type="theft",
                    confidence=0.7,
                    track_ids=[tid],
                    location=self.camera_id,
                    details={"missing_objects": list(stolen)},
                ))

        # ---- 6. UNAUTHORIZED ACCESS ------------------------------------
        for zone in self.restricted_zones:
            zone_name = zone.get("name", "restricted_area")
            polygon = zone.get("polygon", [])
            if not polygon:
                continue
            for det in persons:
                tid = det.track_id
                x1, y1, x2, y2 = det.bbox

                # Check 5 points: center, bottom-center (feet), top-center (head),
                # and left/right mid -- any one inside zone = person is in zone
                check_points = [
                    ((x1 + x2) / 2, (y1 + y2) / 2),   # center
                    ((x1 + x2) / 2, y2),                # feet (bottom-center)
                    ((x1 + x2) / 2, y1),                # head (top-center)
                    (x1, (y1 + y2) / 2),                # left-mid
                    (x2, (y1 + y2) / 2),                # right-mid
                ]
                in_zone = any(self._point_in_polygon(px, py, polygon)
                              for px, py in check_points)
                if in_zone:
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    incidents.append(Incident(
                        incident_type="unauthorized_access",
                        confidence=0.9,
                        track_ids=[tid],
                        location=self.camera_id,
                        details={"zone": zone_name, "position": (round(cx), round(cy))},
                    ))

        return incidents

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _bbox_center(bbox: List[float]) -> Tuple[float, float]:
        return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

    @staticmethod
    def _objects_near_person(
        person_bbox: List[float],
        objects: List[Detection],
        threshold: float,
        frame_shape: Tuple[int, int],
    ) -> set:
        """Return set of class names whose bounding box center is within
        `threshold` fraction of the frame diagonal from the person center."""
        h, w = frame_shape
        diag = (h**2 + w**2) ** 0.5
        px, py = ThreatClassifier._bbox_center(person_bbox)
        nearby = set()
        for obj in objects:
            ox, oy = ThreatClassifier._bbox_center(obj.bbox)
            dist = ((px - ox)**2 + (py - oy)**2) ** 0.5
            if dist < threshold * diag:
                nearby.add(obj.class_name)
        return nearby

    @staticmethod
    def _point_in_polygon(x: float, y: float, polygon: List[Tuple]) -> bool:
        """Ray-casting algorithm to test point in polygon."""
        inside = False
        n = len(polygon)
        px, py = x, y
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            intersect = ((yi > py) != (yj > py)) and \
                        (px < (xj - xi) * (py - yi) / (yj - yi + 1e-9) + xi)
            if intersect:
                inside = not inside
            j = i
        return inside
