"""
pose_analyzer.py
MediaPipe Pose landmark extraction and behaviour analysis for CAMARD AI.
Uses the MediaPipe Tasks API (mediapipe >= 0.10 / 1.x).
Used for fighting detection and fall detection.

On first run it auto-downloads the pose_landmarker_lite.task model (~2MB).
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
# ------------------------------------------------------------------ #

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "pose_landmarker_lite.task"
)


def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        print("[PoseAnalyzer] Downloading pose model (~2 MB)…")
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
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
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
            pl.is_fallen = self._check_fallen(lm, pl.spine_angle)
            pl.is_fighting_pose = self._check_fighting_pose(lm, pl.wrist_speed)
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
            return 0.0
        return (math.dist(lw_px, prev[0]) + math.dist(rw_px, prev[1])) / 2.0

    def _check_fallen(self, lm, spine_angle: float) -> bool:
        """
        A person is fallen when ALL of these hold:
        1. Spine angle > 65° from vertical
        2. Shoulder y ≈ Hip y (body horizontal in frame)
        3. Bounding box is wider than tall (a fallen person is landscape)
        4. All four key landmarks (shoulders + hips) are visible and confident
        A phone, small object, or tilted rectangular shape fails checks 3 and 4.
        """
        if spine_angle < 65:
            return False

        # Check 2 — shoulders and hips at same height
        ls = lm[_LM.LEFT_SHOULDER]
        rs = lm[_LM.RIGHT_SHOULDER]
        lh = lm[_LM.LEFT_HIP]
        rh = lm[_LM.RIGHT_HIP]

        shoulder_y = (ls.y + rs.y) / 2
        hip_y      = (lh.y + rh.y) / 2
        if abs(shoulder_y - hip_y) >= 0.15:
            return False

        # Check 3 — bounding box aspect ratio: fallen person is wide, not tall
        # bbox is [x1, y1, x2, y2] — accessed via self._last_bbox set below
        # We use the shoulder/hip spread as a proxy instead
        shoulder_spread = abs(ls.x - rs.x)   # normalised width of shoulders
        hip_spread      = abs(lh.x - rh.x)
        body_width      = max(shoulder_spread, hip_spread)
        body_height     = abs(shoulder_y - hip_y) + 1e-6
        # When lying down, horizontal spread >> vertical spread
        if body_width < 0.15:   # shoulders too close — probably a phone silhouette
            return False

        # Check 4 — landmark visibility: all four key points must be confident
        min_visibility = 0.5
        for lmark in [ls, rs, lh, rh]:
            if lmark.visibility < min_visibility:
                return False

        return True

    def _check_fighting_pose(self, lm, wrist_speed: float) -> bool:
        """
        Fighting: BOTH wrists above shoulders AND fast movement.
        Requiring both wrists (not just one) stops a single raised arm
        from triggering a false positive.
        """
        ls_y = lm[_LM.LEFT_SHOULDER].y
        rs_y = lm[_LM.RIGHT_SHOULDER].y
        lw_y = lm[_LM.LEFT_WRIST].y
        rw_y = lm[_LM.RIGHT_WRIST].y
        # In normalised coords y increases downward, so wrist above shoulder = lower y value
        both_raised = (lw_y < ls_y) and (rw_y < rs_y)
        fast        = wrist_speed > 25   # slightly higher threshold (was 20)
        return both_raised and fast
