"""
tests/test_modules.py
Unit tests for CAMARD AI modules.
Run: python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest
import time


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def blank_frame(h=480, w=640):
    """Return a plain grey BGR frame."""
    return np.full((h, w, 3), 128, dtype=np.uint8)


# ------------------------------------------------------------------ #
# ThreatDetector
# ------------------------------------------------------------------ #

class TestThreatDetector:
    def test_import(self):
        from ai_modules.detector import ThreatDetector, Detection
        assert ThreatDetector is not None

    def test_detect_returns_list(self):
        from ai_modules.detector import ThreatDetector
        det = ThreatDetector()
        result = det.detect(blank_frame())
        assert isinstance(result, list)

    def test_annotate_no_error(self):
        from ai_modules.detector import ThreatDetector
        det = ThreatDetector()
        frame = blank_frame()
        detections = det.detect(frame)
        annotated = det.annotate_frame(frame, detections)
        assert annotated.shape == frame.shape


# ------------------------------------------------------------------ #
# PoseAnalyzer
# ------------------------------------------------------------------ #

class TestPoseAnalyzer:
    def test_import(self):
        from ai_modules.pose_analyzer import PoseAnalyzer
        assert PoseAnalyzer is not None

    def test_analyze_empty_persons(self):
        from ai_modules.pose_analyzer import PoseAnalyzer
        pa = PoseAnalyzer()
        result = pa.analyze(blank_frame(), [])
        assert result == []


# ------------------------------------------------------------------ #
# ObjectTracker
# ------------------------------------------------------------------ #

class TestObjectTracker:
    def test_import(self):
        from ai_modules.tracker import ObjectTracker
        assert ObjectTracker is not None

    def test_update_empty(self):
        from ai_modules.tracker import ObjectTracker
        tracker = ObjectTracker()
        result = tracker.update(blank_frame(), [])
        assert result == []

    def test_iou_overlapping(self):
        from ai_modules.tracker import ObjectTracker
        iou = ObjectTracker._iou([0, 0, 10, 10], [5, 5, 15, 15])
        assert 0.0 < iou < 1.0

    def test_iou_non_overlapping(self):
        from ai_modules.tracker import ObjectTracker
        iou = ObjectTracker._iou([0, 0, 5, 5], [10, 10, 20, 20])
        assert iou == 0.0


# ------------------------------------------------------------------ #
# ThreatClassifier
# ------------------------------------------------------------------ #

class TestThreatClassifier:
    def test_import(self):
        from ai_modules.threat_classifier import ThreatClassifier, Incident
        assert ThreatClassifier is not None

    def test_classify_empty(self):
        from ai_modules.threat_classifier import ThreatClassifier
        clf = ThreatClassifier()
        incidents = clf.classify([], [], (480, 640))
        assert isinstance(incidents, list)

    def test_weapon_fires_incident(self):
        from ai_modules.detector import Detection
        from ai_modules.threat_classifier import ThreatClassifier
        clf = ThreatClassifier()
        weapon = Detection(
            class_id=99, class_name="knife", confidence=0.85,
            bbox=[100, 100, 150, 150], is_weapon=True
        )
        incidents = clf.classify([weapon], [], (480, 640))
        types = [i.incident_type for i in incidents]
        assert "weapon_presence" in types

    def test_loitering_fires_after_threshold(self):
        from ai_modules.detector import Detection
        from ai_modules.threat_classifier import ThreatClassifier, _TrackState
        clf = ThreatClassifier(loitering_seconds=0.1)  # very short for test
        person = Detection(
            class_id=0, class_name="person", confidence=0.9,
            bbox=[100, 100, 200, 300], is_person=True, track_id=1
        )
        # First call registers the track
        clf.classify([person], [], (480, 640))
        # Backdate first_seen so dwell time exceeds threshold
        clf._track_states[1].first_seen = time.time() - 0.5
        incidents = clf.classify([person], [], (480, 640))
        types = [i.incident_type for i in incidents]
        assert "loitering" in types

    def test_unauthorized_access(self):
        from ai_modules.detector import Detection
        from ai_modules.threat_classifier import ThreatClassifier
        # Zone covers (0,0)-(300,300)
        zones = [{"name": "server_room", "polygon": [(0, 0), (300, 0), (300, 300), (0, 300)]}]
        clf = ThreatClassifier(restricted_zones=zones)
        person = Detection(
            class_id=0, class_name="person", confidence=0.9,
            bbox=[100, 100, 200, 200], is_person=True, track_id=5
        )
        incidents = clf.classify([person], [], (480, 640))
        types = [i.incident_type for i in incidents]
        assert "unauthorized_access" in types

    def test_point_in_polygon(self):
        from ai_modules.threat_classifier import ThreatClassifier
        poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
        assert ThreatClassifier._point_in_polygon(50, 50, poly) is True
        assert ThreatClassifier._point_in_polygon(150, 150, poly) is False


# ------------------------------------------------------------------ #
# RiskAssessor
# ------------------------------------------------------------------ #

class TestRiskAssessor:
    def test_import(self):
        from ai_modules.risk_assessor import RiskAssessor
        assert RiskAssessor is not None

    def test_weapon_always_critical(self):
        from ai_modules.risk_assessor import RiskAssessor
        from ai_modules.threat_classifier import Incident
        inc = Incident(incident_type="weapon_presence", confidence=0.9)
        rr = RiskAssessor().assess([inc])[0]
        assert rr.severity == "Critical"

    def test_loitering_low_confidence_low_severity(self):
        from ai_modules.risk_assessor import RiskAssessor
        from ai_modules.threat_classifier import Incident
        inc = Incident(incident_type="loitering", confidence=0.3)
        rr = RiskAssessor().assess([inc])[0]
        # Low base + low confidence → still Low or Medium at most
        assert rr.severity in ("Low",)

    def test_score_range(self):
        from ai_modules.risk_assessor import RiskAssessor
        from ai_modules.threat_classifier import Incident
        for itype in ["fighting", "falling", "loitering", "theft", "unauthorized_access"]:
            inc = Incident(incident_type=itype, confidence=0.7)
            rr = RiskAssessor().assess([inc])[0]
            assert 0.0 <= rr.score <= 1.0


# ------------------------------------------------------------------ #
# LLMSummarizer (rule-based path only – no API key in test)
# ------------------------------------------------------------------ #

class TestLLMSummarizer:
    def test_import(self):
        from ai_modules.llm_summarizer import LLMSummarizer
        assert LLMSummarizer is not None

    def test_rule_based_summary_all_types(self):
        from ai_modules.llm_summarizer import LLMSummarizer
        from ai_modules.threat_classifier import Incident
        from ai_modules.risk_assessor import RiskAssessor

        summarizer = LLMSummarizer(use_llm=False)
        types = ["fighting", "falling", "weapon_presence",
                 "loitering", "theft", "unauthorized_access"]
        for itype in types:
            inc = Incident(
                incident_type=itype, confidence=0.8, location="test_cam",
                details={"weapon_class": "knife", "spine_angle": 85.0,
                         "dwell_seconds": 60, "missing_objects": ["bag"],
                         "zone": "server_room"},
            )
            rr = RiskAssessor().assess([inc])[0]
            summary = summarizer.summarize(rr)
            assert isinstance(summary, str) and len(summary) > 20, \
                f"Empty summary for {itype}"


# ------------------------------------------------------------------ #
# VideoProcessor
# ------------------------------------------------------------------ #

class TestVideoProcessor:
    def test_import(self):
        from ai_modules.video_processor import VideoProcessor
        assert VideoProcessor is not None

    def test_preprocess_shape(self):
        from ai_modules.video_processor import VideoProcessor
        vp = VideoProcessor(target_width=320, target_height=240)
        raw = np.zeros((720, 1280, 3), dtype=np.uint8)
        processed = vp._preprocess(raw)
        assert processed.shape == (240, 320, 3)
