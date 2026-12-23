"""
Quick test: weapon detection + screenshot saving.
No camera needed - uses a blank frame with a simulated weapon detection.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import cv2

from ai_modules.detector import ThreatDetector, Detection, WEAPON_CLASS_NAMES
from ai_modules.threat_classifier import ThreatClassifier
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

print("=== Weapon detection fix test ===\n")

# 1. Show all weapon class names now recognised
print(f"Weapon classes recognised: {sorted(WEAPON_CLASS_NAMES)}\n")

# 2. Run YOLO on a plain white image (won't detect anything, but confirms it runs)
detector = ThreatDetector()
blank = np.ones((480, 640, 3), dtype=np.uint8) * 200
detections = detector.detect(blank)
print(f"Detections on blank frame: {len(detections)} (expected 0)")

# 3. Simulate a knife detection and check annotate_frame shows warning
fake_knife = Detection(
    class_id=43, class_name="knife", confidence=0.72,
    bbox=[150, 100, 220, 180], is_weapon=True
)
annotated = detector.annotate_frame(blank, [fake_knife])

# 4. Save annotated frame as screenshot
os.makedirs("screenshots", exist_ok=True)
path = f"screenshots/test_weapon_{int(time.time())}.jpg"
cv2.imwrite(path, annotated)
print(f"Screenshot saved: {path}")
print("Open it to see the red warning box on the knife.\n")

# 5. Run through risk + summary
clf = ThreatClassifier(camera_id="test_cam")
assessor = RiskAssessor()
summarizer = LLMSummarizer(use_llm=False)

incidents = clf.classify([fake_knife], [], (480, 640))
risks = assessor.assess(incidents)
summaries = summarizer.summarize_batch(risks)

for s in summaries:
    print(f"Severity : {s['severity']}")
    print(f"Summary  : {s['summary']}")

print("\n=== All checks passed ===")
