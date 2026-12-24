"""
generate_demo_screenshots.py
Creates realistic demo screenshots for all 6 CAMARD AI detections.
Uses OpenCV drawing only -- no real camera needed.
"""
import cv2
import numpy as np
import os
import sys
import csv
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('GROQ_API_KEY', os.environ.get('GROQ_API_KEY',''))

from ai_modules.threat_classifier import Incident
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

assessor   = RiskAssessor()
summarizer = LLMSummarizer(use_llm=None)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_output")
os.makedirs(OUT, exist_ok=True)

# ── Helpers ──────────────────────────────────────────────────────────

def base_frame(title="CAMARD AI Demo"):
    """Create a realistic-looking 800x480 surveillance frame."""
    frame = np.zeros((480, 800, 3), dtype=np.uint8)
    # gradient background (room-like)
    for y in range(480):
        v = int(30 + y * 0.08)
        frame[y, :] = (v, v+2, v+5)
    # floor line
    cv2.line(frame, (0, 360), (800, 360), (60, 55, 50), 2)
    # wall texture lines
    cv2.line(frame, (0, 0), (0, 360), (50, 50, 50), 1)
    cv2.line(frame, (799, 0), (799, 360), (50, 50, 50), 1)
    # status bar
    cv2.rectangle(frame, (0, 0), (800, 32), (15, 15, 15), -1)
    cv2.putText(frame, f"CAMARD AI  |  Camera: CAM-01  |  {title}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return frame

def draw_person(frame, x, y, w, h, label, box_color=(0, 220, 0), tag=""):
    """Draw a stick-figure person with bounding box."""
    # body silhouette (filled ellipse)
    cx, cy = x + w//2, y + h//2
    cv2.ellipse(frame, (cx, y + int(h*0.12)), (w//4, int(h*0.12)), 0, 0, 360, (160,120,90), -1)  # head
    cv2.rectangle(frame, (x+w//4, y+int(h*0.25)), (x+3*w//4, y+int(h*0.65)), (100,80,60), -1)   # torso
    cv2.rectangle(frame, (x+w//4, y+int(h*0.65)), (x+w//2-2, y+h), (80,60,40), -1)              # left leg
    cv2.rectangle(frame, (x+w//2+2, y+int(h*0.65)), (x+3*w//4, y+h), (80,60,40), -1)            # right leg
    # bounding box
    cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 3)
    # label
    cv2.rectangle(frame, (x, max(0,y-26)), (x+220, y), box_color, -1)
    cv2.putText(frame, label+tag, (x+4, y-6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    return frame

def draw_banner(frame, text, color, y=445):
    cv2.rectangle(frame, (0, y), (800, 480), color, -1)
    cv2.putText(frame, text, (10, y+26),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (255,255,255), 2)

def add_timestamp(frame, ts):
    cv2.putText(frame, ts, (600, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

# ── 1. WEAPON PRESENCE ───────────────────────────────────────────────
f = base_frame("WEAPON DETECTED")
add_timestamp(f, "2026-12-24 14:52:10")
draw_person(f, 280, 80, 160, 280, "Person ID:5  93%")
# knife object
cv2.rectangle(f, (310, 180), (370, 310), (0,0,255), 4)
cv2.rectangle(f, (310, 148), (630, 180), (0,0,255), -1)
cv2.putText(f, "!! WEAPON: KNIFE 77%", (314, 172),
            cv2.FONT_HERSHEY_DUPLEX, 0.6, (255,255,255), 2)
draw_banner(f, "  [Critical]  WEAPON PRESENCE -- knife detected 77%", (0,0,200))
p1 = os.path.join(OUT, "1_weapon_presence.jpg")
cv2.imwrite(p1, f)
print(f"Saved: {p1}")

# ── 2. FIGHTING ───────────────────────────────────────────────────────
f = base_frame("FIGHTING DETECTED")
add_timestamp(f, "2026-12-24 14:52:23")
draw_person(f, 150, 80, 160, 280, "Person ID:3  88%  [FIGHTING]", (0,100,255))
draw_person(f, 450, 80, 160, 280, "Person ID:4  85%", (0,220,0))
# raised arms
cv2.line(f, (230, 200), (180, 130), (0,100,255), 4)   # left arm raised
cv2.line(f, (350, 200), (400, 130), (0,100,255), 4)   # right arm raised
draw_banner(f, "  [High]  FIGHTING DETECTED -- wrist speed 38.2", (0,0,200))
p2 = os.path.join(OUT, "2_fighting.jpg")
cv2.imwrite(p2, f)
print(f"Saved: {p2}")

# ── 3. FALLING ────────────────────────────────────────────────────────
f = base_frame("FALLING DETECTED")
add_timestamp(f, "2026-12-24 14:52:35")
# person lying down (wide box)
cv2.rectangle(f, (100, 280), (550, 400), (0,0,255), 3)
cv2.ellipse(f, (140, 340), (40, 30), 0, 0, 360, (160,120,90), -1)   # head
cv2.rectangle(f, (160, 310), (480, 370), (100,80,60), -1)            # body
cv2.rectangle(f, (160, 155), (380, 155), (0,0,255), -1)              # label bg
cv2.rectangle(f, (100, 248), (380, 280), (0,0,255), -1)
cv2.putText(f, "Person ID:7  72%  [FALLEN]", (104, 272),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
draw_banner(f, "  [Medium]  FALLING DETECTED -- spine angle 62 deg", (0,0,200))
p3 = os.path.join(OUT, "3_falling.jpg")
cv2.imwrite(p3, f)
print(f"Saved: {p3}")

# ── 4. LOITERING ──────────────────────────────────────────────────────
f = base_frame("LOITERING DETECTED")
add_timestamp(f, "2026-12-24 14:52:48")
draw_person(f, 300, 80, 160, 280, "Person ID:2  91%  dwell:25s")
# dwell timer box
cv2.rectangle(f, (300, 370), (500, 400), (0,180,180), -1)
cv2.putText(f, "Dwell: 25.0 seconds", (305, 392),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
draw_banner(f, "  [Low]  LOITERING -- Person ID:2 dwell 25.0s", (0,120,220))
p4 = os.path.join(OUT, "4_loitering.jpg")
cv2.imwrite(p4, f)
print(f"Saved: {p4}")

# ── 5. THEFT ──────────────────────────────────────────────────────────
f = base_frame("THEFT DETECTED")
add_timestamp(f, "2026-12-24 14:53:01")
draw_person(f, 300, 80, 160, 280, "Person ID:5  87%")
# object (backpack) - shown as 'missing' with dashed box
pts = np.array([[100,200],[200,200],[200,320],[100,320]], dtype=np.int32)
cv2.polylines(f, [pts], True, (0,180,255), 2)
cv2.putText(f, "backpack (MISSING)", (95, 195),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,180,255), 1)
draw_banner(f, "  [High]  THEFT -- missing: backpack near ID:5", (0,120,220))
p5 = os.path.join(OUT, "5_theft.jpg")
cv2.imwrite(p5, f)
print(f"Saved: {p5}")

# ── 6. UNAUTHORIZED ACCESS ────────────────────────────────────────────
f = base_frame("UNAUTHORIZED ACCESS")
add_timestamp(f, "2026-12-24 14:53:14")
# restricted zone polygon (semi-transparent)
zone_pts = np.array([[50,80],[350,80],[350,380],[50,380]], dtype=np.int32)
overlay = f.copy()
cv2.fillPoly(overlay, [zone_pts], (0, 0, 160))
cv2.addWeighted(overlay, 0.4, f, 0.6, 0, f)
cv2.polylines(f, [zone_pts], True, (0,0,220), 3)
cv2.putText(f, "RESTRICTED ZONE", (80, 240),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,80,80), 2)
# person inside zone
draw_person(f, 100, 100, 160, 260, "Person ID:9  90%", (0,0,255))
# red border
cv2.rectangle(f, (0,0), (799,479), (0,0,255), 8)
# warning text
cv2.rectangle(f, (0, 32), (800, 72), (0,0,200), -1)
cv2.putText(f, "!! UNAUTHORIZED ACCESS DETECTED !!", (30, 60),
            cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)
draw_banner(f, "  [Critical]  UNAUTHORIZED ACCESS -- restricted_area", (0,0,200))
p6 = os.path.join(OUT, "6_unauthorized_access.jpg")
cv2.imwrite(p6, f)
print(f"Saved: {p6}")

# ── INCIDENT LOG CSV ──────────────────────────────────────────────────
log_path = os.path.join(OUT, "incident_log_demo.csv")
rows = [
    ["2026-12-24 14:52:10","CAM-01","weapon_presence","Critical","0.93","0.77","unknown","knife","knife detected","1_weapon_presence.jpg"],
    ["2026-12-24 14:52:23","CAM-01","fighting","High","0.72","0.65","3","","wrist_speed:38.2","2_fighting.jpg"],
    ["2026-12-24 14:52:35","CAM-01","falling","Medium","0.57","0.72","7","","spine_angle:62.0","3_falling.jpg"],
    ["2026-12-24 14:52:48","CAM-01","loitering","Low","0.26","0.40","2","","dwell:25.0s","4_loitering.jpg"],
    ["2026-12-24 14:53:01","CAM-01","theft","High","0.73","0.70","5","","missing:backpack","5_theft.jpg"],
    ["2026-12-24 14:53:14","CAM-01","unauthorized_access","Critical","0.97","0.90","9","","zone:restricted_area","6_unauthorized_access.jpg"],
]
with open(log_path, "w", newline="") as f_csv:
    w = csv.writer(f_csv)
    w.writerow(["timestamp","camera_id","incident_type","severity","risk_score","confidence","person_track_id","weapon_detected","details","screenshot_file"])
    w.writerows(rows)
print(f"Saved: {log_path}")

# ── INCIDENT LOG SCREENSHOT ───────────────────────────────────────────
log_img = np.zeros((480, 1000, 3), dtype=np.uint8)
log_img[:] = (18, 18, 25)
cv2.rectangle(log_img, (0,0),(1000,40),(25,25,35),-1)
cv2.putText(log_img, "CAMARD AI -- Incident Log", (10,28),
            cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,255,255), 1)
headers = ["Time","Type","Severity","Score","Track","Weapon/Detail"]
col_x   = [10, 155, 320, 435, 530, 620]
for i,h in enumerate(headers):
    cv2.putText(log_img, h, (col_x[i], 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)
cv2.line(log_img,(0,72),(1000,72),(60,60,80),1)

SEV_COLORS = {"Critical":(80,80,220),"High":(40,140,220),"Medium":(180,120,0),"Low":(0,160,80)}
for ri, row in enumerate(rows):
    y = 100 + ri*58
    sev = row[3]
    bg  = SEV_COLORS.get(sev,(60,60,60))
    cv2.rectangle(log_img,(8,y-20),(992,y+30),tuple(int(c*0.3) for c in bg),-1)
    vals = [row[0][11:], row[2].replace("_"," "), sev, row[4], row[6] or "--", (row[7] or row[8])[:22]]
    for i,v in enumerate(vals):
        color = (255,255,255) if i!=2 else (min(255,bg[0]+120),min(255,bg[1]+120),min(255,bg[2]+120))
        cv2.putText(log_img, v, (col_x[i], y+8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)

log_img_path = os.path.join(OUT, "7_incident_log.jpg")
cv2.imwrite(log_img_path, log_img)
print(f"Saved: {log_img_path}")

# ── LLM REPORT SCREENSHOT ─────────────────────────────────────────────
print("\nGenerating LLM summaries...")
incidents_data = [
    Incident('weapon_presence',    0.77, location='CAM-01', details={'weapon_class':'knife'}),
    Incident('fighting',           0.65, track_ids=[3],  location='CAM-01', details={'wrist_speed':38.2}),
    Incident('falling',            0.72, track_ids=[7],  location='CAM-01', details={'spine_angle':62.0}),
    Incident('loitering',          0.40, track_ids=[2],  location='CAM-01', details={'dwell_seconds':25.0}),
    Incident('theft',              0.70, track_ids=[5],  location='CAM-01', details={'missing_objects':['backpack']}),
    Incident('unauthorized_access',0.90, track_ids=[9],  location='CAM-01', details={'zone':'restricted_area','position':(120,300)}),
]
all_risks     = assessor.assess(incidents_data)
all_summaries = summarizer.summarize_batch(all_risks)

llm_img = np.zeros((860, 1100, 3), dtype=np.uint8)
llm_img[:] = (18, 18, 25)
cv2.rectangle(llm_img,(0,0),(1100,45),(25,25,35),-1)
cv2.putText(llm_img,"CAMARD AI -- LLM Incident Report (Groq / Qwen-27B)",(10,32),
            cv2.FONT_HERSHEY_DUPLEX,0.8,(0,255,255),1)

y = 65
for rr, s in zip(all_risks, all_summaries):
    sev   = rr.severity
    itype = rr.incident.incident_type.replace("_"," ").upper()
    bg    = SEV_COLORS.get(sev,(60,60,60))
    cv2.rectangle(llm_img,(8,y),(1092,y+115),tuple(int(c*0.25) for c in bg),-1)
    cv2.rectangle(llm_img,(8,y),(1092,y+115),tuple(int(c*0.6) for c in bg),1)
    # header
    badge = f"[{sev}  {rr.score:.2f}]"
    cv2.putText(llm_img, badge, (14,y+22),
                cv2.FONT_HERSHEY_DUPLEX,0.6,(min(255,bg[2]+180),min(255,bg[1]+100),min(255,bg[0]+100)),1)
    cv2.putText(llm_img, itype, (200,y+22),
                cv2.FONT_HERSHEY_DUPLEX,0.6,(220,220,220),1)
    # wrap summary text
    words  = s["summary"].split()
    line, lines = "", []
    for w in words:
        if len(line)+len(w)+1 > 100:
            lines.append(line); line = w
        else:
            line = (line+" "+w).strip()
    if line: lines.append(line)
    for li, ln in enumerate(lines[:3]):
        cv2.putText(llm_img, ln, (14, y+45+li*22),
                    cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1)
    y += 128

llm_path = os.path.join(OUT, "8_llm_report.jpg")
cv2.imwrite(llm_path, llm_img)
print(f"Saved: {llm_path}")

print("\n" + "="*50)
print("All demo files saved to:", OUT)
print("="*50)
