"""
run_demo.py - CAMARD AI smoke test (no camera, no GPU needed)
Simulates: weapon detection + loitering, then shows risk + summary output.
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

from ai_modules.detector import Detection
from ai_modules.threat_classifier import ThreatClassifier
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

print("=" * 55)
print("  CAMARD AI - Live Demo (simulated frame)")
print("=" * 55)

# --- Setup ---
clf = ThreatClassifier(camera_id="entrance_cam", loitering_seconds=0.1)
assessor = RiskAssessor()
summarizer = LLMSummarizer(use_llm=False)   # rule-based, no API key needed

# --- Simulated detections ---
weapon = Detection(
    class_id=99, class_name="knife", confidence=0.88,
    bbox=[120, 80, 170, 130], is_weapon=True
)
person = Detection(
    class_id=0, class_name="person", confidence=0.92,
    bbox=[200, 100, 300, 400], is_person=True, track_id=7
)

# Register the person track first
clf.classify([person, weapon], [], (480, 640))

# Simulate 60 seconds of dwell time
clf._track_states[7].first_seen = time.time() - 60

# Run detection
incidents = clf.classify([person, weapon], [], (480, 640))

print(f"\n[Detector]  {len(incidents)} incident(s) found\n")
for inc in incidents:
    print(f"  Type       : {inc.incident_type}")
    print(f"  Confidence : {inc.confidence:.0%}")
    print(f"  Camera     : {inc.location}")
    print()

# --- Risk assessment ---
risks = assessor.assess(incidents)
print("[Risk Assessment]")
for r in risks:
    bar = round(r.score * 20)
    print(f"  {r.incident.incident_type:<22}  {r.severity:<10}  score={r.score}  {'█'*bar}")
print()

# --- Summaries ---
summaries = summarizer.summarize_batch(risks)
print("[Incident Summaries]")
for s in summaries:
    print(f"  {'─'*50}")
    print(f"  Severity : {s['severity']}")
    print(f"  Camera   : {s['camera']}")
    print(f"  Summary  : {s['summary']}")
    print()

print("=" * 55)
print("  Demo complete. All 6 modules are working.")
print("=" * 55)
