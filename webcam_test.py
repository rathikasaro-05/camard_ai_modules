"""
webcam_test.py - CAMARD AI Live Webcam
All 6 detections active:
  - weapon_presence  (YOLO)
  - fighting         (MediaPipe pose - wrist speed + raised arms)
  - falling          (MediaPipe pose - spine angle)
  - loitering        (Deep SORT dwell time)
  - theft            (object disappearance)
  - unauthorized_access (virtual polygon zones)
RED banner  : weapon / fighting / falling
ORANGE banner: loitering / theft / unauthorized_access
Screenshot every 10 seconds per incident type.
Incident log: incident_log/incident_log.csv
Press Q to quit.
"""
import sys, os, csv, time, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2

def _beep(freq, duration):
    """Play a beep using a generated WAV file through Windows Media Player."""
    try:
        import struct, wave, os, tempfile, subprocess
        ms = int(duration)
        hz = int(freq)
        sample_rate = 44100
        num_samples = int(sample_rate * ms / 1000)
        import math
        samples = [int(32767 * math.sin(2 * math.pi * hz * i / sample_rate))
                   for i in range(num_samples)]
        tmp = os.path.join(tempfile.gettempdir(), f'camard_beep_{hz}.wav')
        with wave.open(tmp, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(struct.pack(f'<{num_samples}h', *samples))
        import winsound
        winsound.PlaySound(tmp, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception:
        pass
from ai_modules.detector import ThreatDetector
from ai_modules.tracker import ObjectTracker
from ai_modules.pose_analyzer import PoseAnalyzer
from ai_modules.threat_classifier import ThreatClassifier
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer
from ai_modules.backend_bridge import BackendBridge

# ── Folders ───────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")
LOG_DIR        = os.path.join(BASE_DIR, "incident_log")
LOG_FILE       = os.path.join(LOG_DIR, "incident_log.csv")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── Incident log ──────────────────────────────────────────────────────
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

# ── Banner color: RED for dangerous, ORANGE for others ───────────────
RED_INCIDENTS    = {"weapon_presence", "fighting", "falling"}
ORANGE_INCIDENTS = {"loitering", "theft", "unauthorized_access"}

def banner_color(itype):
    if itype in RED_INCIDENTS:
        return (0, 0, 220)      # RED
    return (0, 120, 220)        # ORANGE

# ── Ignore common desk objects for theft (stops false positives) ──────
IGNORE_THEFT_OBJECTS = {
    "cell phone", "laptop", "keyboard", "mouse", "book",
    "cup", "bottle", "toothbrush", "remote", "clock",
    "tv", "monitor", "chair", "potted plant", "couch",
    "dining table", "refrigerator", "microwave", "sink",
    # extra misclassified background objects seen in log:
    "tie", "train", "suitcase", "umbrella", "handbag",
    "backpack", "bench", "vase", "scissors", "wine glass",
    "fork", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "carrot", "pizza", "donut", "cake", "bed",
    "toilet", "laptop", "tv", "oven", "toaster", "hair drier"
}

# ── Zone file path (defined early so model-load block can read it) ────
ZONE_FILE = os.path.join(BASE_DIR, "restricted_zone.txt")

# ── Load models ───────────────────────────────────────────────────────
print("Loading AI models (first run ~30s)...")
detector   = ThreatDetector(model_path="camard_best.pt", confidence=0.30)
tracker    = ObjectTracker()
pose       = PoseAnalyzer()
classifier = ThreatClassifier(camera_id="webcam", loitering_seconds=20)
assessor   = RiskAssessor()
summarizer = LLMSummarizer(use_llm=None)
bridge     = BackendBridge(backend_url="http://localhost:8080")
print("Backend bridge ready (syncs to Spring Boot when running).")
print("Models loaded OK.")

# Zone starts EMPTY every session -- user must draw it fresh (press Z)
_zone_polygon = []
# Delete any saved zone file so old zone never auto-loads
if os.path.exists(ZONE_FILE):
    os.remove(ZONE_FILE)

# Patch classifier to filter desk-object theft
_orig_classify = classifier.classify
def _patched_classify(detections, poses, frame_shape):
    incidents = _orig_classify(detections, poses, frame_shape)
    filtered = []
    for inc in incidents:
        if inc.incident_type == "theft":
            missing = set(inc.details.get("missing_objects", []))
            if missing.issubset(IGNORE_THEFT_OBJECTS):
                continue
        filtered.append(inc)
    return filtered
classifier.classify = _patched_classify

# ── Open webcam ───────────────────────────────────────────────────────
print("Opening webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("Webcam open! Press Q in the window to quit.")
print("Press Z to draw a restricted zone. No zone = no unauthorized access alerts.\n")

# ── Restricted zone setup ─────────────────────────────────────────────
_zone_points  = []   # points being drawn
_drawing_zone = False
# _zone_polygon already loaded and set into classifier above -- don't reset it here

def save_zone(polygon):
    with open(ZONE_FILE, 'w') as f:
        for x, y in polygon:
            f.write(f"{x},{y}\n")

def mouse_callback(event, x, y, flags, param):
    global _zone_points, _zone_polygon, _drawing_zone
    if _drawing_zone and event == cv2.EVENT_LBUTTONDOWN:
        _zone_points.append((x, y))
        print(f"Zone point {len(_zone_points)}: ({x}, {y})")

cv2.namedWindow("CAMARD AI - Live", cv2.WINDOW_NORMAL)
cv2.resizeWindow("CAMARD AI - Live", 800, 540)
cv2.setMouseCallback("CAMARD AI - Live", mouse_callback)

# ── State ─────────────────────────────────────────────────────────────
_cooldown:        dict = {}   # last alert fire time per incident type
_last_screenshot: dict = {}   # last screenshot time per incident type
_banners:         list = []   # (text, color, expire_time)

COOLDOWN_SECS       = 10
SCREENSHOT_INTERVAL = 10   # screenshot every 10s while incident is active

# Track ID set for accurate person count
_active_track_ids: set = set()

detections = []
risks      = []
summaries  = []
poses      = []
frame_idx  = 0

# Pose runs every 4th frame — catches faster movements
POSE_INTERVAL = 4

while True:
    ret, raw = cap.read()
    if not ret:
        time.sleep(0.05)
        continue

    frame     = cv2.resize(raw, (640, 480))
    frame_idx += 1

    # ── Run AI every 2nd frame ────────────────────────────────────────
    if frame_idx % 2 == 0:
        detections = detector.detect(frame)
        detections = tracker.update(frame, detections)

        # Update restricted zone in classifier whenever it changes
        if _zone_polygon:
            classifier.restricted_zones = [{"name": "restricted_area", "polygon": _zone_polygon}]

        # Pose analysis every 4th frame — catches faster movements
        persons = detector.get_persons(detections)
        if frame_idx % POSE_INTERVAL == 0 and persons:
            poses = pose.analyze(frame, persons)
        elif frame_idx % POSE_INTERVAL != 0:
            pass   # keep last poses
        else:
            poses = []

        h, w      = frame.shape[:2]
        incidents = classifier.classify(detections, poses, (h, w))
        risks     = assessor.assess(incidents)
        summaries = summarizer.summarize_batch(risks)

        # Accurate person count — unique confirmed track IDs only
        _active_track_ids = {
            d.track_id for d in detections
            if d.is_person and d.track_id is not None
        }

    # ── Draw bounding boxes ───────────────────────────────────────────
    display = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(639, x2), min(479, y2)

        if det.is_weapon:
            # Thick RED box + warning tag
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 4)
            tag = f"!! WEAPON: {det.class_name.upper()} {det.confidence:.0%}"
            cv2.rectangle(display, (x1, max(0, y1-30)), (x1+300, y1), (0,0,255), -1)
            cv2.putText(display, tag, (x1+3, y1-8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255,255,255), 2)

        elif det.is_person:
            # Green box, track ID, confidence
            tid   = f" ID:{det.track_id}" if det.track_id is not None else ""
            label = f"Person{tid} {det.confidence:.0%}"

            # Check if this person has a pose flag
            box_color = (0, 220, 0)   # default green
            pose_tag  = ""
            for pl in poses:
                if pl.track_id == det.track_id:
                    if pl.is_fallen:
                        box_color = (0, 0, 255)   # red if fallen
                        pose_tag  = " [FALLEN]"
                    elif pl.is_fighting_pose:
                        box_color = (0, 100, 255)  # orange-red if fighting
                        pose_tag  = " [FIGHTING]"
                    break

            label += pose_tag
            cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)
            cv2.rectangle(display, (x1, max(0, y1-22)), (x1+180, y1), box_color, -1)
            cv2.putText(display, label, (x1+3, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,0,0), 1)
        else:
            # Blue box for other detected objects
            cv2.rectangle(display, (x1, y1), (x2, y2), (200, 140, 0), 1)
            cv2.putText(display, det.class_name, (x1, max(10, y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,140,0), 1)

    # ── Top status bar ────────────────────────────────────────────────
    person_count = len(_active_track_ids)
    weapon_count = sum(1 for d in detections if d.is_weapon)
    pose_count   = len(poses)
    cv2.rectangle(display, (0, 0), (640, 28), (20, 20, 20), -1)
    status = (f"CAMARD AI  |  Persons:{person_count}"
              f"  Weapons:{weapon_count}"
              f"  Pose:{pose_count}  Frame:{frame_idx}")
    cv2.putText(display, status, (6, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)

    # ── Handle incidents ──────────────────────────────────────────────
    now = time.time()
    for rr, s in zip(risks, summaries):
        itype    = rr.incident.incident_type
        severity = rr.severity
        inc      = rr.incident

        # Cooldown
        if now - _cooldown.get(itype, 0) < COOLDOWN_SECS:
            continue
        _cooldown[itype] = now

        # On-screen banner
        color = banner_color(itype)
        label = itype.replace("_", " ").upper()
        _banners.append((f"  [{severity}]  {label}", color, now + 6))

        # Beep for Critical and High incidents (Windows built-in, no install)
        if severity in ("Critical", "High"):
            try:
                if severity == "Critical":
                    threading.Thread(target=_beep, args=(1200, 400), daemon=True).start()
                else:
                    threading.Thread(target=_beep, args=(900, 250), daemon=True).start()
            except Exception:
                pass   # silent fail on non-Windows

        # Console print
        print(f"[ALERT] {severity:<10} | {itype:<22} | {s['summary'][:85]}")

        # Screenshot every 10 seconds
        if now - _last_screenshot.get(itype, 0) >= SCREENSHOT_INTERVAL:
            _last_screenshot[itype] = now
            ts    = time.strftime("%Y%m%d_%H%M%S")
            fname = f"{ts}_{itype}.jpg"
            spath = os.path.join(SCREENSHOT_DIR, fname)
            cv2.imwrite(spath, display)
            print(f"[SCREENSHOT] {spath}")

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
            # Send to Spring Boot backend (non-blocking)
            bridge.send(rr, s['summary'], camera_id="webcam", screenshot_path=spath)

    # ── Draw alert banners at bottom ──────────────────────────────────
    _banners[:] = [b for b in _banners if b[2] > now]
    for idx, (text, color, _) in enumerate(reversed(_banners)):
        y_base = 478 - idx * 36
        cv2.rectangle(display, (0, y_base - 27), (640, y_base + 4), color, -1)
        cv2.putText(display, text, (8, y_base - 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 2)

    # ── Draw restricted zone on frame ────────────────────────────────
    if _zone_polygon and len(_zone_polygon) >= 3:
        import numpy as np_cv
        pts = np_cv.array(_zone_polygon, np_cv.int32).reshape((-1, 1, 2))
        cv2.polylines(display, [pts], True, (0, 0, 200), 3)
        # Semi-transparent red fill
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 160))
        cv2.addWeighted(overlay, 0.35, display, 0.65, 0, display)
        # Label
        cx = sum(p[0] for p in _zone_polygon) // len(_zone_polygon)
        cy = sum(p[1] for p in _zone_polygon) // len(_zone_polygon)
        cv2.putText(display, "RESTRICTED ZONE", (cx - 70, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 80, 80), 2)

    # Flash red border when unauthorized access is active
    unauth_active = any('UNAUTHORIZED' in b[0].upper() or 'unauthorized' in b[0].lower()
                        for b in _banners)
    if unauth_active:
        thick = 8
        cv2.rectangle(display, (0, 0), (639, 479), (0, 0, 255), thick)
        cv2.rectangle(display, (0, 29), (640, 70), (0, 0, 200), -1)
        cv2.putText(display, "!! UNAUTHORIZED ACCESS DETECTED !!",
                    (30, 60), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)

    # Show "press Z to draw zone" hint when no zone exists
    if not _zone_polygon and not _drawing_zone:
        cv2.putText(display, "Press Z to draw restricted zone",
                    (5, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

    # Show zone drawing in progress
    if _drawing_zone:
        for pt in _zone_points:
            cv2.circle(display, pt, 5, (0, 255, 255), -1)
        if len(_zone_points) >= 2:
            for i in range(len(_zone_points) - 1):
                cv2.line(display, _zone_points[i], _zone_points[i+1], (0, 255, 255), 2)

    # ── Show ──────────────────────────────────────────────────────────
    cv2.imshow("CAMARD AI - Live", display)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('z') or key == ord('Z'):
        _drawing_zone = not _drawing_zone
        _zone_points = []
        print("Zone drawing ON — click 4 corners on the webcam window" if _drawing_zone else "Zone drawing OFF")
    elif key == 13 and _drawing_zone and len(_zone_points) >= 3:  # Enter key
        _zone_polygon = _zone_points.copy()
        _zone_points  = []
        _drawing_zone = False
        save_zone(_zone_polygon)
        classifier.restricted_zones = [{"name": "restricted_area", "polygon": _zone_polygon}]
        print(f"Restricted zone saved and activated: {_zone_polygon}")
    elif key == 27 and _drawing_zone:  # Escape
        _zone_points  = []
        _drawing_zone = False
        print("Zone drawing cancelled")

cap.release()
cv2.destroyAllWindows()
print(f"\nStopped. Log: {LOG_FILE}")
print(f"Screenshots: {SCREENSHOT_DIR}")
