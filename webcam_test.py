"""
webcam_test.py - CAMARD AI Live Webcam
- Bounding boxes always visible (green=person, red=weapon)
- Alert banner stays on screen for 5 seconds
- Screenshot every 10 seconds when any incident is active
- Incident log saved to incident_log/incident_log.csv
- Theft only fires for truly suspicious objects (not everyday items)
Press Q in the window to quit.
"""
import sys, os, csv, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from ai_modules.detector import ThreatDetector
from ai_modules.tracker import ObjectTracker
from ai_modules.threat_classifier import ThreatClassifier
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

# ── Folders ───────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")
LOG_DIR        = os.path.join(BASE_DIR, "incident_log")
LOG_FILE       = os.path.join(LOG_DIR, "incident_log.csv")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── Incident log CSV ──────────────────────────────────────────────────
LOG_HEADERS = [
    "timestamp", "camera_id", "incident_type", "severity",
    "risk_score", "confidence", "person_track_id",
    "weapon_detected", "details", "screenshot_file"
]
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow(LOG_HEADERS)

def write_log(row):
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([row.get(h, "") for h in LOG_HEADERS])

# ── Load models ───────────────────────────────────────────────────────
print("Loading AI models (may take 20-30 seconds on first run)...")
detector   = ThreatDetector(confidence=0.4)
tracker    = ObjectTracker()
classifier = ThreatClassifier(camera_id="webcam", loitering_seconds=20)
assessor   = RiskAssessor()
summarizer = LLMSummarizer(use_llm=False)
print("Models loaded OK.")

# ── Disable theft for common desk objects (false positives) ───────────
# These appear on every desk so they should not trigger theft
IGNORE_THEFT_OBJECTS = {
    "cell phone", "laptop", "keyboard", "mouse", "book",
    "cup", "bottle", "toothbrush", "remote", "clock",
    "tv", "monitor", "chair", "potted plant"
}

# Patch the classifier's object inventory to ignore common items
_orig_classify = classifier.classify

def _patched_classify(detections, poses, frame_shape):
    incidents = _orig_classify(detections, poses, frame_shape)
    # Remove theft incidents caused only by common desk objects
    filtered = []
    for inc in incidents:
        if inc.incident_type == "theft":
            missing = set(inc.details.get("missing_objects", []))
            if missing.issubset(IGNORE_THEFT_OBJECTS):
                continue   # skip — only common items, not real theft
        filtered.append(inc)
    return filtered

classifier.classify = _patched_classify

# ── Open webcam ───────────────────────────────────────────────────────
print("Opening webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("ERROR: Cannot open webcam. Make sure it is connected.")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("Webcam open! Window should appear. Press Q to quit.\n")

# Force window to appear immediately
cv2.namedWindow("CAMARD AI - Live", cv2.WINDOW_NORMAL)
cv2.resizeWindow("CAMARD AI - Live", 800, 520)

# ── State ─────────────────────────────────────────────────────────────
_cooldown: dict = {}          # last alert time per incident type
COOLDOWN_SECS   = 10          # seconds between same-type alerts

_banners: list  = []          # active on-screen banners: (text, color, expire)
_last_screenshot_time: dict = {}  # last screenshot time per incident type
SCREENSHOT_INTERVAL = 10      # save screenshot every 10 seconds per type

frame_idx = 0

while True:
    ret, raw = cap.read()
    if not ret:
        # Try to reconnect
        time.sleep(0.1)
        continue

    frame = cv2.resize(raw, (640, 480))
    frame_idx += 1

    # ── Detect every 2nd frame ────────────────────────────────────────
    if frame_idx % 2 == 0:
        detections = detector.detect(frame)
        detections = tracker.update(frame, detections)
        h, w = frame.shape[:2]
        incidents  = classifier.classify(detections, [], (h, w))
        risks      = assessor.assess(incidents)
        summaries  = summarizer.summarize_batch(risks)
    else:
        # Keep last detections on odd frames
        try:
            detections
        except NameError:
            detections = []
            risks      = []
            summaries  = []

    # ── Draw bounding boxes ───────────────────────────────────────────
    display = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(639, x2), min(479, y2)

        if det.is_weapon:
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 4)
            tag = f"WEAPON:{det.class_name.upper()}"
            cv2.rectangle(display, (x1, max(0, y1-28)), (x1+280, y1), (0,0,255), -1)
            cv2.putText(display, tag, (x1+3, y1-7),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255,255,255), 2)
        elif det.is_person:
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 220, 0), 2)
            tid   = f" ID:{det.track_id}" if det.track_id else ""
            label = f"Person{tid}"
            cv2.rectangle(display, (x1, max(0, y1-22)), (x1+120, y1), (0,220,0), -1)
            cv2.putText(display, label, (x1+3, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
        else:
            cv2.rectangle(display, (x1, y1), (x2, y2), (200, 140, 0), 1)
            cv2.putText(display, det.class_name, (x1, max(10, y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,140,0), 1)

    # ── Top status bar ────────────────────────────────────────────────
    persons = sum(1 for d in detections if d.is_person)
    weapons = sum(1 for d in detections if d.is_weapon)
    cv2.rectangle(display, (0, 0), (640, 28), (20, 20, 20), -1)
    cv2.putText(display, f"CAMARD AI  |  Persons:{persons}  Weapons:{weapons}  Frame:{frame_idx}",
                (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)

    # ── Handle incidents ──────────────────────────────────────────────
    now = time.time()
    for rr, s in zip(risks, summaries):
        itype    = rr.incident.incident_type
        severity = rr.severity
        inc      = rr.incident

        # Cooldown check
        if now - _cooldown.get(itype, 0) < COOLDOWN_SECS:
            continue
        _cooldown[itype] = now

        # Banner color
        bcolor = (0, 0, 220) if severity in ("Critical", "High") else (0, 120, 220)
        banner_text = f"  [{severity}]  {itype.replace('_',' ').upper()}"
        _banners.append((banner_text, bcolor, now + 5))

        # Console alert
        print(f"[ALERT] {severity:<10} | {itype:<22} | {s['summary'][:85]}")

        # Screenshot every 10 seconds per type
        last_ss = _last_screenshot_time.get(itype, 0)
        if now - last_ss >= SCREENSHOT_INTERVAL:
            _last_screenshot_time[itype] = now
            ts    = time.strftime("%Y%m%d_%H%M%S")
            fname = f"{ts}_{itype}.jpg"
            spath = os.path.join(SCREENSHOT_DIR, fname)
            cv2.imwrite(spath, display)
            print(f"[SCREENSHOT] {spath}")

            # Log to CSV
            tid_str    = ",".join(str(t) for t in inc.track_ids) if inc.track_ids else "unknown"
            weapon_str = inc.details.get("weapon_class", "")
            write_log({
                "timestamp":       time.strftime("%Y-%m-%d %H:%M:%S"),
                "camera_id":       inc.location or "webcam",
                "incident_type":   itype,
                "severity":        severity,
                "risk_score":      rr.score,
                "confidence":      round(inc.confidence, 2),
                "person_track_id": tid_str,
                "weapon_detected": weapon_str,
                "details":         str(inc.details),
                "screenshot_file": fname,
            })

    # ── Draw alert banners at bottom ──────────────────────────────────
    _banners[:] = [b for b in _banners if b[2] > now]  # remove expired
    for idx, (text, color, _) in enumerate(reversed(_banners)):
        y_pos = 478 - idx * 36
        cv2.rectangle(display, (0, y_pos - 26), (640, y_pos + 4), color, -1)
        cv2.putText(display, text, (8, y_pos - 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 2)

    # ── Show frame — MUST run every loop ─────────────────────────────
    cv2.imshow("CAMARD AI - Live", display)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nStopped. Log saved: {LOG_FILE}")
print(f"Screenshots in:    {SCREENSHOT_DIR}")
