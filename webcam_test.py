"""
webcam_test.py - Live webcam test for CAMARD AI
- Bounding boxes on all detected persons and objects
- Red alert banner on screen for each incident
- Screenshots saved inside camard_ai/screenshots/
- All incidents logged to camard_ai/incident_log/incident_log.csv
Press Q in the window to quit.
"""
import sys, os, csv, time
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
from ai_modules.detector import ThreatDetector
from ai_modules.tracker import ObjectTracker
from ai_modules.threat_classifier import ThreatClassifier
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

# ── Folders (inside the project) ─────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")
LOG_DIR        = os.path.join(BASE_DIR, "incident_log")
LOG_FILE       = os.path.join(LOG_DIR, "incident_log.csv")

os.makedirs(SCREENSHOT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── Incident log CSV setup ────────────────────────────────────────────
LOG_HEADERS = [
    "timestamp", "camera_id", "incident_type", "severity",
    "risk_score", "confidence", "person_track_id",
    "weapon_detected", "details", "screenshot_file"
]

def init_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(LOG_HEADERS)

def write_log(row: dict):
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([row.get(h, "") for h in LOG_HEADERS])

init_log()

# ── Load models ───────────────────────────────────────────────────────
print("Loading AI models (first run may take 30 seconds)...")
detector   = ThreatDetector(confidence=0.35)
tracker    = ObjectTracker()
# Cooldown: theft needs 10s between alerts to stop false-positive spam
classifier = ThreatClassifier(camera_id="webcam", loitering_seconds=20)
assessor   = RiskAssessor()
summarizer = LLMSummarizer(use_llm=False)
print("Models loaded. Opening webcam...")

# ── Open webcam ───────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)   # fallback to index 1
if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("Webcam open! Press Q in the window to quit.\n")

# ── Per-incident cooldown (avoid spam) ───────────────────────────────
_last_alert_time: dict = {}
COOLDOWN_SECS = 8   # minimum seconds between same-type alerts

# ── Active alert banner state ─────────────────────────────────────────
_active_alerts: list = []   # list of (text, color, expire_time)

frame_idx = 0

while True:
    ret, raw = cap.read()
    if not ret:
        print("Lost webcam feed.")
        break

    frame = cv2.resize(raw, (640, 480))
    frame_idx += 1

    # Process every 2nd frame for speed
    if frame_idx % 2 != 0:
        cv2.imshow("CAMARD AI - Live (press Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # ── 1. Detection ──────────────────────────────────────────────────
    detections = detector.detect(frame)
    detections = tracker.update(frame, detections)

    # ── 2. Classification ─────────────────────────────────────────────
    h, w = frame.shape[:2]
    incidents = classifier.classify(detections, [], (h, w))
    risks     = assessor.assess(incidents)
    summaries = summarizer.summarize_batch(risks)

    # ── 3. Draw bounding boxes ────────────────────────────────────────
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]

        if det.is_weapon:
            # Thick red box + warning banner
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 4)
            banner = f"!! WEAPON: {det.class_name.upper()} {det.confidence:.0%}"
            cv2.rectangle(annotated, (x1, max(0, y1-30)), (x1+320, y1), (0, 0, 255), -1)
            cv2.putText(annotated, banner, (x1+2, y1-8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
        elif det.is_person:
            # Green box for person
            tid = f" ID:{det.track_id}" if det.track_id else ""
            label = f"Person{tid} {det.confidence:.0%}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.rectangle(annotated, (x1, max(0, y1-22)), (x1+len(label)*9, y1), (0, 220, 0), -1)
            cv2.putText(annotated, label, (x1+2, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        else:
            # Blue box for other objects
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 160, 0), 2)
            cv2.putText(annotated, det.class_name, (x1, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)

    # ── 4. Status bar at top ──────────────────────────────────────────
    persons = sum(1 for d in detections if d.is_person)
    weapons = sum(1 for d in detections if d.is_weapon)
    cv2.rectangle(annotated, (0, 0), (640, 30), (30, 30, 30), -1)
    cv2.putText(annotated, f"CAMARD AI  |  Persons: {persons}  Weapons: {weapons}  Frame: {frame_idx}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    # ── 5. Process incidents ──────────────────────────────────────────
    now = time.time()
    screenshot_saved = ""

    for rr, s in zip(risks, summaries):
        itype = rr.incident.incident_type
        severity = rr.severity

        # Cooldown check
        last = _last_alert_time.get(itype, 0)
        if now - last < COOLDOWN_SECS:
            continue
        _last_alert_time[itype] = now

        # Add to active alert banner
        color = (0, 0, 255) if severity in ("Critical", "High") else (0, 140, 255)
        expire = now + 5   # show banner for 5 seconds
        _active_alerts.append((f"[{severity}] {itype.replace('_',' ').upper()}", color, expire))

        # Print to console
        print(f"[ALERT] {severity:<10} | {itype:<22} | {s['summary'][:90]}")

        # Save screenshot
        ts_str    = time.strftime("%Y%m%d_%H%M%S")
        fname     = f"{ts_str}_{itype}.jpg"
        spath     = os.path.join(SCREENSHOT_DIR, fname)
        cv2.imwrite(spath, annotated)
        screenshot_saved = fname
        print(f"[SCREENSHOT] {spath}")

        # Write to incident log
        inc = rr.incident
        tid_str = ",".join(str(t) for t in inc.track_ids) if inc.track_ids else "unknown"
        weapon_str = inc.details.get("weapon_class", "")
        write_log({
            "timestamp":        time.strftime("%Y-%m-%d %H:%M:%S"),
            "camera_id":        inc.location or "webcam",
            "incident_type":    itype,
            "severity":         severity,
            "risk_score":       rr.score,
            "confidence":       round(inc.confidence, 2),
            "person_track_id":  tid_str,
            "weapon_detected":  weapon_str,
            "details":          str(inc.details),
            "screenshot_file":  screenshot_saved,
        })

    # ── 6. Draw active alert banners on frame ─────────────────────────
    _active_alerts[:] = [a for a in _active_alerts if a[2] > now]  # remove expired
    for idx, (text, color, _) in enumerate(_active_alerts):
        y_pos = 480 - 40 - idx * 36
        cv2.rectangle(annotated, (0, y_pos - 24), (640, y_pos + 8), color, -1)
        cv2.putText(annotated, text, (10, y_pos),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)

    # ── 7. Show frame ─────────────────────────────────────────────────
    cv2.imshow("CAMARD AI - Live (press Q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nSession ended. Incident log: {LOG_FILE}")
