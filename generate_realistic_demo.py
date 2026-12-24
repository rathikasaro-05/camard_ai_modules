"""
generate_realistic_demo.py
Generates realistic-looking CCTV-style demo screenshots for all 6 detections.
All drawing is done with OpenCV -- no external images needed.
"""
import cv2, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('GROQ_API_KEY', os.environ.get('GROQ_API_KEY',''))

from ai_modules.threat_classifier import Incident
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

assessor   = RiskAssessor()
summarizer = LLMSummarizer(use_llm=None)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_output")
os.makedirs(OUT, exist_ok=True)

# ── Realistic CCTV background ─────────────────────────────────────────
def cctv_bg(w=800, h=480):
    """Draw a realistic office/corridor background."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # floor
    img[320:] = (90, 85, 78)
    # wall
    img[:320] = (165, 155, 145)
    # wall-floor shadow
    cv2.rectangle(img, (0,310),(w,340),(70,65,60),-1)
    # ceiling line
    img[:30] = (140,135,130)
    # door
    cv2.rectangle(img,(550,80),(680,320),(110,100,90),-1)
    cv2.rectangle(img,(550,80),(680,320),(80,70,60),2)
    cv2.circle(img,(665,205),6,(180,160,120),-1)
    # window
    cv2.rectangle(img,(120,80),(280,220),(190,200,180),-1)
    cv2.rectangle(img,(120,80),(280,220),(80,70,60),2)
    cv2.line(img,(200,80),(200,220),(80,70,60),1)
    cv2.line(img,(120,150),(280,150),(80,70,60),1)
    # CCTV noise overlay
    noise = np.random.randint(0,12,(h,w,3),dtype=np.uint8)
    img = cv2.add(img, noise)
    # scanline effect (every 4 rows slightly darker)
    for y in range(0,h,4):
        img[y] = (img[y].astype(np.int32) - 8).clip(0,255).astype(np.uint8)
    return img

def draw_realistic_person(img, x, y, w, h, skin=(180,130,100), shirt=(60,80,140), pants=(40,40,60)):
    """Draw a realistic stick person with skin/clothing colors."""
    # shadow
    cv2.ellipse(img,(x+w//2, y+h+6),(w//3,8),0,0,360,(50,45,40),-1)
    # legs
    cv2.rectangle(img,(x+w//4,     y+int(h*0.62)),(x+w//2-3, y+h),    pants,-1)
    cv2.rectangle(img,(x+w//2+3,   y+int(h*0.62)),(x+3*w//4, y+h),    pants,-1)
    # shoes
    cv2.rectangle(img,(x+w//4-3,   y+h-15),(x+w//2+3, y+h),  (25,20,15),-1)
    cv2.rectangle(img,(x+w//2,     y+h-15),(x+3*w//4+3,y+h), (25,20,15),-1)
    # torso
    cv2.rectangle(img,(x+w//5,     y+int(h*0.25)),(x+4*w//5, y+int(h*0.63)), shirt,-1)
    # arms
    cv2.rectangle(img,(x,          y+int(h*0.25)),(x+w//5+2,  y+int(h*0.55)), shirt,-1)
    cv2.rectangle(img,(x+4*w//5-2, y+int(h*0.25)),(x+w,       y+int(h*0.55)), shirt,-1)
    # hands
    cv2.circle(img,(x+w//10,       y+int(h*0.55)),(w//10), skin,-1)
    cv2.circle(img,(x+w-w//10,     y+int(h*0.55)),(w//10), skin,-1)
    # neck
    cv2.rectangle(img,(x+2*w//5,  y+int(h*0.13)),(x+3*w//5,  y+int(h*0.26)), skin,-1)
    # head
    cv2.ellipse(img,(x+w//2, y+int(h*0.09)),(w//4, int(h*0.11)),0,0,360,skin,-1)
    # hair
    cv2.ellipse(img,(x+w//2, y+int(h*0.04)),(w//4, int(h*0.07)),0,180,360,(40,25,15),-1)
    # eyes
    cv2.circle(img,(x+w//2-w//10, y+int(h*0.08)), 3,(30,20,15),-1)
    cv2.circle(img,(x+w//2+w//10, y+int(h*0.08)), 3,(30,20,15),-1)

def status_bar(img, persons, weapons, frame_num, ts):
    cv2.rectangle(img,(0,0),(800,32),(10,10,15),-1)
    txt = f"CAMARD AI  |  Persons:{persons}  Weapons:{weapons}  Frame:{frame_num}  |  {ts}"
    cv2.putText(img, txt,(6,22),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,200),1)

def banner(img, text, color, y=445):
    cv2.rectangle(img,(0,y),(800,480),color,-1)
    cv2.putText(img, text,(10,y+26),cv2.FONT_HERSHEY_DUPLEX,0.72,(255,255,255),2)

def bbox_label(img, x1,y1,x2,y2, label, color, thickness=2):
    cv2.rectangle(img,(x1,y1),(x2,y2),color,thickness)
    (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.48,1)
    cv2.rectangle(img,(x1,max(0,y1-22)),(x1+tw+6,y1),color,-1)
    cv2.putText(img,label,(x1+3,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,0,0),1)

RED    = (0,0,220)
ORANGE = (0,120,220)
GREEN  = (0,210,0)

# ── 1. WEAPON PRESENCE ───────────────────────────────────────────────
img = cctv_bg()
draw_realistic_person(img, 300,60,160,290)
# knife in hand
cv2.rectangle(img,(310,210),(325,320),(160,160,180),-1)
cv2.rectangle(img,(316,320),(320,360),(100,90,80),-1)
# weapon box
cv2.rectangle(img,(295,195),(345,375),(0,0,255),3)
cv2.rectangle(img,(295,165),(560,197),(0,0,255),-1)
cv2.putText(img,"!! WEAPON: KNIFE  77%",(298,190),cv2.FONT_HERSHEY_DUPLEX,0.6,(255,255,255),2)
bbox_label(img,295,60,470,355,"Person ID:5  93%",GREEN)
status_bar(img,1,1,142,"2026-12-24 14:52:10")
banner(img,"  [Critical]  WEAPON PRESENCE -- knife detected 77%",RED)
cv2.imwrite(os.path.join(OUT,"1_weapon_presence.jpg"),img)
print("Saved: 1_weapon_presence.jpg")

# ── 2. FIGHTING ───────────────────────────────────────────────────────
img = cctv_bg()
draw_realistic_person(img,160,60,150,280,shirt=(180,60,60))
draw_realistic_person(img,460,60,150,280,shirt=(60,60,180))
# raised fists
cv2.circle(img,(160,120),18,(180,130,100),-1)
cv2.circle(img,(470,120),18,(180,130,100),-1)
cv2.line(img,(205,130),(160,100),(180,130,100),8)
cv2.line(img,(510,130),(470,100),(180,130,100),8)
bbox_label(img,155,55,315,345,"Person ID:3  88%  [FIGHTING]",(0,100,255),3)
bbox_label(img,455,55,615,345,"Person ID:4  85%",GREEN)
status_bar(img,2,0,198,"2026-12-24 14:52:23")
banner(img,"  [High]  FIGHTING DETECTED -- wrist speed 38.2",RED)
cv2.imwrite(os.path.join(OUT,"2_fighting.jpg"),img)
print("Saved: 2_fighting.jpg")

# ── 3. FALLING ────────────────────────────────────────────────────────
img = cctv_bg()
# person lying on floor (rotated 90deg appearance)
pts = np.array([[100,290],[560,290],[560,400],[100,400]],np.int32)
cv2.fillPoly(img,[pts],(60,80,140))   # shirt/body
cv2.ellipse(img,(130,345),(30,38),0,0,360,(180,130,100),-1)   # head
cv2.rectangle(img,(160,310),(520,380),(60,80,140),-1)         # torso
cv2.rectangle(img,(430,355),(520,400),(40,40,60),-1)          # legs
# bounding box (wide = fallen person shape)
cv2.rectangle(img,(90,278),(565,415),(0,0,255),3)
cv2.rectangle(img,(90,250),(395,278),(0,0,255),-1)
cv2.putText(img,"Person ID:7  72%  [FALLEN]",(93,272),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
status_bar(img,1,0,247,"2026-12-24 14:52:35")
banner(img,"  [Medium]  FALLING DETECTED -- spine angle 62 deg",RED)
cv2.imwrite(os.path.join(OUT,"3_falling.jpg"),img)
print("Saved: 3_falling.jpg")

# ── 4. LOITERING ──────────────────────────────────────────────────────
img = cctv_bg()
draw_realistic_person(img,310,60,160,285,shirt=(40,120,80))
bbox_label(img,305,55,475,350,"Person ID:2  91%  dwell:25s",GREEN)
# dwell bar
cv2.rectangle(img,(305,355),(475,378),(0,180,120),-1)
cv2.putText(img,"Dwell time: 25.0 seconds",(310,372),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,0,0),1)
# position dot history (shows person stayed in place)
for px,py,r in [(390,200,4),(392,205,3),(388,202,3),(391,198,3)]:
    cv2.circle(img,(px,py),r,(0,255,0),-1)
status_bar(img,1,0,319,"2026-12-24 14:52:48")
banner(img,"  [Low]  LOITERING -- Person ID:2 dwell 25.0s",ORANGE)
cv2.imwrite(os.path.join(OUT,"4_loitering.jpg"),img)
print("Saved: 4_loitering.jpg")

# ── 5. THEFT ──────────────────────────────────────────────────────────
img = cctv_bg()
draw_realistic_person(img,310,60,160,285,shirt=(100,60,140))
bbox_label(img,305,55,475,350,"Person ID:5  87%",GREEN)
# backpack (missing -- dashed outline)
for i in range(0,120,8):
    cv2.line(img,(100,220+i),(100,228+i),(0,180,255),2)
    cv2.line(img,(200,220+i),(200,228+i),(0,180,255),2)
for i in range(0,100,8):
    cv2.line(img,(100+i,220),(108+i,220),(0,180,255),2)
    cv2.line(img,(100+i,340),(108+i,340),(0,180,255),2)
cv2.putText(img,"backpack",(104,214),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,180,255),1)
cv2.putText(img,"MISSING",(112,338),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,180,255),1)
status_bar(img,1,0,384,"2026-12-24 14:53:01")
banner(img,"  [High]  THEFT -- missing: backpack near Person ID:5",ORANGE)
cv2.imwrite(os.path.join(OUT,"5_theft.jpg"),img)
print("Saved: 5_theft.jpg")

# ── 6. UNAUTHORIZED ACCESS ────────────────────────────────────────────
img = cctv_bg()
# restricted zone
zone = np.array([[40,40],[340,40],[340,420],[40,420]],np.int32)
ov   = img.copy()
cv2.fillPoly(ov,[zone],(0,0,180))
cv2.addWeighted(ov,0.35,img,0.65,0,img)
cv2.polylines(img,[zone],True,(0,0,220),3)
cv2.putText(img,"RESTRICTED",(90,220),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,70,70),2)
cv2.putText(img,"ZONE",(120,260),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,70,70),2)
# person inside zone
draw_realistic_person(img,80,60,160,285,shirt=(180,100,40))
bbox_label(img,75,55,245,350,"Person ID:9  90%",(0,0,255),3)
# red border + warning
cv2.rectangle(img,(0,0),(799,479),(0,0,255),8)
cv2.rectangle(img,(0,32),(800,74),(0,0,180),-1)
cv2.putText(img,"!! UNAUTHORIZED ACCESS DETECTED !!",(25,62),cv2.FONT_HERSHEY_DUPLEX,0.78,(255,255,255),2)
status_bar(img,1,0,421,"2026-12-24 14:53:14")
banner(img,"  [Critical]  UNAUTHORIZED ACCESS -- restricted_area",RED)
cv2.imwrite(os.path.join(OUT,"6_unauthorized_access.jpg"),img)
print("Saved: 6_unauthorized_access.jpg")

# ── 7. INCIDENT LOG ───────────────────────────────────────────────────
log_img = np.zeros((420,1050,3),dtype=np.uint8)
log_img[:] = (18,18,25)
cv2.rectangle(log_img,(0,0),(1050,42),(25,25,38),-1)
cv2.putText(log_img,"CAMARD AI  |  Incident Log  |  Session: 2026-12-24",
            (10,28),cv2.FONT_HERSHEY_DUPLEX,0.72,(0,255,255),1)
hdrs=["Time","Incident Type","Severity","Risk Score","Conf.","Track ID","Details"]
cx=[10,135,310,435,530,615,700]
for i,h in enumerate(hdrs):
    cv2.putText(log_img,h,(cx[i],62),cv2.FONT_HERSHEY_SIMPLEX,0.42,(150,150,160),1)
cv2.line(log_img,(0,68),(1050,68),(55,55,70),1)
rows=[
    ("14:52:10","weapon_presence","Critical","0.93","77%","--","knife"),
    ("14:52:23","fighting","High","0.72","65%","3","wrist_speed:38.2"),
    ("14:52:35","falling","Medium","0.57","72%","7","spine_angle:62°"),
    ("14:52:48","loitering","Low","0.26","40%","2","dwell:25.0s"),
    ("14:53:01","theft","High","0.73","70%","5","missing:backpack"),
    ("14:53:14","unauthorized_access","Critical","0.97","90%","9","zone:restricted_area"),
]
SC={"Critical":(80,80,220),"High":(40,140,220),"Medium":(180,120,0),"Low":(0,160,80)}
for ri,row in enumerate(rows):
    y=92+ri*52
    bg=SC.get(row[2],(60,60,60))
    cv2.rectangle(log_img,(6,y-18),(1044,y+28),tuple(int(c*0.18) for c in bg),-1)
    for ci,val in enumerate(row):
        col=(255,255,255) if ci!=2 else tuple(min(255,c+140) for c in bg)
        cv2.putText(log_img,val,(cx[ci],y+8),cv2.FONT_HERSHEY_SIMPLEX,0.43,col,1)
cv2.imwrite(os.path.join(OUT,"7_incident_log.jpg"),log_img)
print("Saved: 7_incident_log.jpg")

# ── 8. LLM REPORT ────────────────────────────────────────────────────
print("\nCalling Groq for real LLM summaries...")
incs=[
    Incident('weapon_presence',    0.77,location='CAM-01',details={'weapon_class':'knife'}),
    Incident('fighting',           0.65,track_ids=[3],location='CAM-01',details={'wrist_speed':38.2}),
    Incident('falling',            0.72,track_ids=[7],location='CAM-01',details={'spine_angle':62.0}),
    Incident('loitering',          0.40,track_ids=[2],location='CAM-01',details={'dwell_seconds':25.0}),
    Incident('theft',              0.70,track_ids=[5],location='CAM-01',details={'missing_objects':['backpack']}),
    Incident('unauthorized_access',0.90,track_ids=[9],location='CAM-01',details={'zone':'restricted_area','position':(120,300)}),
]
risks=assessor.assess(incs)
sums=summarizer.summarize_batch(risks)

llm=np.zeros((880,1200,3),dtype=np.uint8); llm[:]=( 18,18,25)
cv2.rectangle(llm,(0,0),(1200,46),(25,25,38),-1)
cv2.putText(llm,"CAMARD AI  |  LLM Incident Report  |  Groq API (Qwen-27B)  |  2026-12-24",
            (10,32),cv2.FONT_HERSHEY_DUPLEX,0.7,(0,255,255),1)
y=58
for rr,s in zip(risks,sums):
    sev=rr.severity; itype=rr.incident.incident_type.replace("_"," ").upper()
    bg=SC.get(sev,(60,60,60))
    cv2.rectangle(llm,(6,y),(1194,y+124),tuple(int(c*0.2) for c in bg),-1)
    cv2.rectangle(llm,(6,y),(6+5,y+124),bg,-1)
    cv2.rectangle(llm,(6,y),(1194,y+124),tuple(int(c*0.55) for c in bg),1)
    badge=f" {sev}  {rr.score:.2f} "
    (bw,bh),_=cv2.getTextSize(badge,cv2.FONT_HERSHEY_SIMPLEX,0.48,1)
    cv2.rectangle(llm,(14,y+6),(14+bw+4,y+6+bh+4),bg,-1)
    cv2.putText(llm,badge,(15,y+6+bh),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,0,0),1)
    cv2.putText(llm,itype,(14+bw+14,y+22),cv2.FONT_HERSHEY_DUPLEX,0.6,(230,230,230),1)
    cv2.putText(llm,f"Confidence: {rr.incident.confidence:.0%}  |  Camera: {rr.incident.location}",
                (900,y+22),cv2.FONT_HERSHEY_SIMPLEX,0.42,(160,160,160),1)
    words=s["summary"].split(); line=""; lines=[]
    for w in words:
        if len(line)+len(w)+1>112: lines.append(line); line=w
        else: line=(line+" "+w).strip()
    if line: lines.append(line)
    for li,ln in enumerate(lines[:3]):
        cv2.putText(llm,ln,(14,y+46+li*24),cv2.FONT_HERSHEY_SIMPLEX,0.42,(210,210,210),1)
    y+=132
cv2.rectangle(llm,(0,y+8),(1200,y+36),(20,20,30),-1)
cv2.putText(llm,"Summaries generated by Groq API (free tier)  |  Model: qwen/qwen3.8-27b  |  CAMARD AI Real-Time Surveillance System",
            (10,y+26),cv2.FONT_HERSHEY_SIMPLEX,0.4,(100,100,120),1)
cv2.imwrite(os.path.join(OUT,"8_llm_report_real.jpg"),llm)
print("Saved: 8_llm_report_real.jpg")

print("\n=== ALL 8 FILES SAVED to demo_output/ ===")
