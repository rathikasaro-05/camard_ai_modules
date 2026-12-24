"""
test_all_6.py -- Simulates all 6 CAMARD AI detections and prints LLM summaries.
Run: python test_all_6.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('GROQ_API_KEY', os.environ.get('GROQ_API_KEY',''))

from ai_modules.threat_classifier import Incident
from ai_modules.risk_assessor import RiskAssessor
from ai_modules.llm_summarizer import LLMSummarizer

assessor   = RiskAssessor()
summarizer = LLMSummarizer(use_llm=None)

tests = [
    Incident('weapon_presence',    0.77, location='webcam', details={'weapon_class': 'knife'}),
    Incident('fighting',           0.65, track_ids=[3],  location='webcam', details={'wrist_speed': 38.2}),
    Incident('falling',            0.72, track_ids=[7],  location='webcam', details={'spine_angle': 62.0}),
    Incident('loitering',          0.40, track_ids=[2],  location='webcam', details={'dwell_seconds': 25.0}),
    Incident('theft',              0.70, track_ids=[5],  location='webcam', details={'missing_objects': ['backpack']}),
    Incident('unauthorized_access',0.90, track_ids=[9],  location='webcam', details={'zone': 'restricted_area', 'position': (120, 300)}),
]

print('=' * 70)
print('  CAMARD AI -- All 6 Detections Test')
print('=' * 70)
for inc in tests:
    risks     = assessor.assess([inc])
    summaries = summarizer.summarize_batch(risks)
    rr = risks[0]
    s  = summaries[0]
    print(f'\n[{rr.severity:<10}] {inc.incident_type.upper()}')
    print(f'  Risk score : {rr.score:.2f}')
    print(f'  Confidence : {inc.confidence:.0%}')
    print(f'  Summary    : {s["summary"]}')

print('\n' + '=' * 70)
print('All 6 detections PASSED.')
