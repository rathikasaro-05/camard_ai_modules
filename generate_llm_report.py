"""
generate_llm_report.py
Generates a real LLM report image using actual Groq API output.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('GROQ_API_KEY', os.environ.get('GROQ_API_KEY',''))

import cv2
import numpy as np
from ai_modules.threat_classifier import Incident
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

assessor   = RiskAssessor()
summarizer = LLMSummarizer(use_llm=None)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_output")
os.makedirs(OUT, exist_ok=True)

incidents_data = [
    Incident('weapon_presence',    0.77, location='CAM-01', details={'weapon_class':'knife'}),
    Incident('fighting',           0.65, track_ids=[3],  location='CAM-01', details={'wrist_speed':38.2}),
    Incident('falling',            0.72, track_ids=[7],  location='CAM-01', details={'spine_angle':62.0}),
    Incident('loitering',          0.40, track_ids=[2],  location='CAM-01', details={'dwell_seconds':25.0}),
    Incident('theft',              0.70, track_ids=[5],  location='CAM-01', details={'missing_objects':['backpack']}),
    Incident('unauthorized_access',0.90, track_ids=[9],  location='CAM-01', details={'zone':'restricted_area','position':(120,300)}),
]

print("Calling Groq API for real LLM summaries...")
all_risks     = assessor.assess(incidents_data)
all_summaries = summarizer.summarize_batch(all_risks)

# Print real summaries
print("\n=== REAL LLM SUMMARIES FROM GROQ ===\n")
for rr, s in zip(all_risks, all_summaries):
    print(f"[{rr.severity}] {rr.incident.incident_type.upper()}")
    print(f"  {s['summary']}\n")

SEV_COLORS = {
    "Critical": (80,  80, 220),
    "High":     (40, 140, 220),
    "Medium":   (180,120,   0),
    "Low":      (  0,160,  80),
}

llm_img = np.zeros((920, 1200, 3), dtype=np.uint8)
llm_img[:] = (18, 18, 25)

# Header
cv2.rectangle(llm_img, (0,0), (1200,50), (25,25,38), -1)
cv2.putText(llm_img, "CAMARD AI  |  LLM Incident Report  |  Powered by Groq (Qwen-27B)",
            (12, 34), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0,255,255), 1)
cv2.putText(llm_img, "Generated: 2026-12-24",
            (950, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

y = 68
for rr, s in zip(all_risks, all_summaries):
    sev   = rr.severity
    itype = rr.incident.incident_type.replace("_"," ").upper()
    bg    = SEV_COLORS.get(sev, (60,60,60))
    dark  = tuple(int(c*0.22) for c in bg)
    bord  = tuple(min(255,int(c*0.7)) for c in bg)
    text_col = tuple(min(255, c+150) for c in bg)

    cv2.rectangle(llm_img, (8,y), (1192, y+128), dark, -1)
    cv2.rectangle(llm_img, (8,y), (1192, y+128), bord, 1)
    cv2.rectangle(llm_img, (8,y), (8+6, y+128), bg, -1)   # left accent bar

    # Severity badge
    badge = f" {sev.upper()}  score:{rr.score:.2f} "
    (bw,bh),_ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(llm_img, (18, y+8), (18+bw+6, y+8+bh+4), bg, -1)
    cv2.putText(llm_img, badge, (20, y+8+bh),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

    # Incident type
    cv2.putText(llm_img, itype, (200, y+28),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (230,230,230), 1)

    # Confidence
    conf_str = f"Confidence: {rr.incident.confidence:.0%}"
    cv2.putText(llm_img, conf_str, (900, y+28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

    # Summary text -- word wrap at 110 chars
    words  = s["summary"].split()
    line, lines = "", []
    for w in words:
        if len(line)+len(w)+1 > 108:
            lines.append(line); line = w
        else:
            line = (line+" "+w).strip()
    if line: lines.append(line)

    for li, ln in enumerate(lines[:3]):
        cv2.putText(llm_img, ln, (20, y+52+li*24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210,210,210), 1)

    y += 138

# Footer
cv2.rectangle(llm_img, (0, y+10), (1200, y+40), (25,25,38), -1)
cv2.putText(llm_img, "CAMARD AI -- Real-Time AI Surveillance System  |  LLM Module: Groq API (Free Tier)",
            (12, y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100,100,120), 1)

out_path = os.path.join(OUT, "8_llm_report_real.jpg")
cv2.imwrite(out_path, llm_img)
print(f"\nSaved: {out_path}")
