"""
pose_analyzer.py
MediaPipe Pose landmark extraction and behaviour analysis for CAMARD AI.
Uses the MediaPipe Tasks API (mediapipe >= 0.10 / 1.x).
Used for fighting detection and fall detection.

On first run it auto-downloads the pose_landmarker_full.task model (~30MB).
"""

import math
import os
import urllib.request
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
import mediapipe as mp


# ------------------------------------------------------------------ #
# Model asset – auto-downloaded once
# Full model is much more accurate than lite for hip/ankle landmarks
# ------------------------------------------------------------------ #

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "pose_landmarker_full.task"
)


def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        print("[PoseAnalyzer] Downloading full pose model (~30 MB)…")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[PoseAnalyzer] Model downloaded.")


# ------------------------------------------------------------------ #
# Landmark indices (PoseLandmark enum)
# ------------------------------------------------------------------ #

_LM = mp.tasks.vision.PoseLandmark


@dataclass
class PoseLandmarks:
    """Extracted pose data for one person."""
    landmarks: list           # list of NormalizedLandmark
    bbox: List[float]         # [x1, y1, x2, y2] in original frame pixels
    track_id: Optional[int] = None
    spine_angle: float = 0.0
    wrist_speed: float = 0.0
    is_fallen: bool = False
    is_fighting_pose: bool = False


class PoseAnalyzer:
    """
    Wraps MediaPipe PoseLandmarker (Tasks API) to extract and analyse
    human pose landmarks per person crop.

    Usage:
        analyzer = PoseAnalyzer()
        pose_list = analyzer.analyze(frame, person_detections)
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.45,
        min_tracking_confidence: float = 0.45,
    ):
        _ensure_model()

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._wrist_history: dict = {}

        # Temporal state for falling: track_id -> consecutive fallen frame count
        self._fall_frames: dict = {}
        # Minimum consecutive frames to confirm a fall (reduces false positives)
        self._FALL_CONFIRM_FRAMES = 2

        # Fighting: keep last 4 wrist speeds per track to detect sustained movement
        self._wrist_speed_history: dict = {}   # track_id -> deque of speeds
        self._FIGHT_SPEED_WINDOW   = 4         # frames to average
        self._FIGHT_SPEED_THRESH   = 18        # avg speed threshold

    def analyze(self, frame: np.ndarray, person_detections: list) -> List[PoseLandmarks]:
        """
        Run pose estimation on each person crop.

        Args:
            frame: Full BGR frame (numpy array).
            person_detections: List of Detection objects with is_person=True.

        Returns:
            List of PoseLandmarks objects.
        """
        import cv2
        h, w = frame.shape[:2]
        results_list: List[PoseLandmarks] = []

        for det in person_detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=crop_rgb,
            )
            result = self._landmarker.detect(mp_image)

            if not result.pose_landmarks:
                continue

            lm = result.pose_landmarks[0]   # first (and only) pose
            crop_h, crop_w = crop.shape[:2]

            pl = PoseLandmarks(
                landmarks=lm,
                bbox=det.bbox,
                track_id=det.track_id,
            )
            pl.spine_angle = self._spine_angle(lm)
            pl.wrist_speed = self._wrist_speed(lm, det.track_id, crop_w, crop_h)

            # Falling: check raw signal + bbox aspect ratio
            raw_fallen = self._check_fallen(lm, pl.spine_angle, det.bbox)

            # Temporal smoothing: require 2 consecutive fallen frames
            tid_key = det.track_id if det.track_id is not None else -1
            if raw_fallen:
                self._fall_frames[tid_key] = self._fall_frames.get(tid_key, 0) + 1
            else:
                self._fall_frames[tid_key] = max(0, self._fall_frames.get(tid_key, 0) - 1)
            pl.is_fallen = self._fall_frames.get(tid_key, 0) >= self._FALL_CONFIRM_FRAMES

            pl.is_fighting_pose = self._check_fighting_pose(lm, pl.wrist_speed, det.track_id)
            results_list.append(pl)

        return results_list

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _lm_xy(self, lm, idx: int) -> Tuple[float, float]:
        p = lm[idx]
        return p.x, p.y

    def _spine_angle(self, lm) -> float:
        """Angle of the spine from vertical (0° = upright, 90° = fallen)."""
        ls = self._lm_xy(lm, _LM.LEFT_SHOULDER)
        rs = self._lm_xy(lm, _LM.RIGHT_SHOULDER)
        lh = self._lm_xy(lm, _LM.LEFT_HIP)
        rh = self._lm_xy(lm, _LM.RIGHT_HIP)

        mid_s = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        mid_h = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
        dx = mid_s[0] - mid_h[0]
        dy = mid_s[1] - mid_h[1]
        return math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    def _wrist_speed(self, lm, track_id, crop_w: int, crop_h: int) -> float:
        """Average pixel displacement of wrists since last frame."""
        lw = self._lm_xy(lm, _LM.LEFT_WRIST)
        rw = self._lm_xy(lm, _LM.RIGHT_WRIST)
        lw_px = (lw[0] * crop_w, lw[1] * crop_h)
        rw_px = (rw[0] * crop_w, rw[1] * crop_h)

        key = track_id if track_id is not None else -1
        prev = self._wrist_history.get(key)
        self._wrist_history[key] = (lw_px, rw_px)

        if prev is None:
            speed = 0.0
        else:
            speed = (math.dist(lw_px, prev[0]) + math.dist(rw_px, prev[1])) / 2.0

        # Keep rolling speed history for sustained-movement check
        from collections import deque
        hist = self._wrist_speed_history.setdefault(key, deque(maxlen=self._FIGHT_SPEED_WINDOW))
        hist.append(speed)
        return speed

    def _avg_wrist_speed(self, track_id) -> float:
        """Average wrist speed over the last N frames."""
        key = track_id if track_id is not None else -1
        hist = self._wrist_speed_history.get(key)
        if not hist:
            return 0.0
        return sum(hist) / len(hist)

    def _check_fallen(self, lm, spine_angle: float, bbox: List[float] = None) -> bool:
        """
        A person is fallen when ANY of these are true:
        1. Spine angle > 50° (body strongly tilted)
        2. Ankles near or above hips in frame (horizontal body)
        3. Nose below hips (head lower than waist = lying down)
        4. Bounding box is wider than tall (person shape = horizontal)

        Bbox check (4) is the most reliable for a webcam -- a standing person
        always has a taller-than-wide box; a fallen person has a wider box.
        ONLY use bbox check when box is also large (>100px tall) -- small/close
        crops can be wide without the person being fallen.
        """
        # Check 4: bbox wider than tall AND large enough to be a real body
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            box_w = x2 - x1
            box_h = y2 - y1
            # Only fire if box is clearly landscape AND at least 100px tall
            # (avoids close-up face crops triggering this)
            if box_h > 100 and (box_w / box_h) > 1.6:
                return True

        # Check 1: spine strongly tilted
        if spine_angle > 50:
            return True

        try:
            lh_y = lm[_LM.LEFT_HIP].y
            rh_y = lm[_LM.RIGHT_HIP].y
            hip_y_avg = (lh_y + rh_y) / 2

            # Check 2: ankles near same height as hips (body horizontal)
            la_y = lm[_LM.LEFT_ANKLE].y
            ra_y = lm[_LM.RIGHT_ANKLE].y
            ankle_y_avg = (la_y + ra_y) / 2
            if ankle_y_avg < hip_y_avg + 0.08:
                return True

            # Check 3: nose below hips (lying down)
            nose_y = lm[_LM.NOSE].y
            if nose_y > hip_y_avg + 0.08:
                return True

        except Exception:
            pass

        return False

    def _check_fighting_pose(self, lm, wrist_speed: float, track_id=None) -> bool:
        """
        Fighting: AT LEAST ONE wrist raised above shoulder AND sustained fast
        movement over last N frames (avg speed > threshold).
        Using avg speed stops a single sudden jerk from firing.
        One wrist raised is enough -- real punches use one arm at a time.
        """
        ls_y = lm[_LM.LEFT_SHOULDER].y
        rs_y = lm[_LM.RIGHT_SHOULDER].y
        lw_y = lm[_LM.LEFT_WRIST].y
        rw_y = lm[_LM.RIGHT_WRIST].y
        # y increases downward -- wrist above shoulder means lower y value
        left_raised  = lw_y < ls_y - 0.04
        right_raised = rw_y < rs_y - 0.04
        one_raised   = left_raised or right_raised

        # Use sustained average speed rather than instantaneous
        avg_speed = self._avg_wrist_speed(track_id)
        fast = avg_speed > self._FIGHT_SPEED_THRESH

        return one_raised and fast
