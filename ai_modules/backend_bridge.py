"""
backend_bridge.py
Sends CAMARD AI detections to the Spring Boot backend in real time.

Usage:
    bridge = BackendBridge(backend_url="http://localhost:8080")
    bridge.send(risk_result, summary_text, camera_id="webcam")

The backend stores incidents in memory and serves them to the React dashboard
at GET /api/incidents.
"""

import requests
import time
import threading
from typing import Optional

# Map AI module incident types -> Spring Boot IncidentType enum
_TYPE_MAP = {
    "weapon_presence":    "WEAPON",
    "fighting":           "VIOLENCE",
    "falling":            "FALL",
    "loitering":          "ANOMALY",
    "theft":              "THEFT",
    "unauthorized_access":"INTRUSION",
}

# Map severity -> RiskLevel enum
_SEVERITY_MAP = {
    "Critical": "CRITICAL",
    "High":     "HIGH",
    "Medium":   "MEDIUM",
    "Low":      "LOW",
}


class BackendBridge:
    """
    Non-blocking HTTP bridge: sends incidents to Spring Boot backend.
    Each send() call runs in a background thread so the webcam loop never stalls.
    """

    def __init__(self, backend_url: str = "http://localhost:8080"):
        self.backend_url = backend_url.rstrip("/")
        self._session = requests.Session()
        self._ok = None   # None = not checked yet

    def is_alive(self) -> bool:
        """Check if the backend is reachable."""
        try:
            r = self._session.get(f"{self.backend_url}/api/test", timeout=2)
            return r.status_code == 200
        except Exception:
            return False

    def send(self, risk_result, summary: str, camera_id: str = "webcam",
             screenshot_path: Optional[str] = None):
        """
        Send one incident to the backend (non-blocking).

        Args:
            risk_result: RiskResult object from RiskAssessor.
            summary: LLM or rule-based summary string.
            camera_id: Camera identifier.
            screenshot_path: Path to saved screenshot (optional).
        """
        inc = risk_result.incident
        payload = {
            "cameraId":     1,          # default camera ID in backend
            "cameraName":   camera_id,
            "incidentType": _TYPE_MAP.get(inc.incident_type, "ANOMALY"),
            "severity":     _SEVERITY_MAP.get(risk_result.severity, "LOW"),
            "riskScore":    round(risk_result.score * 100, 1),   # 0-100
            "confidence":   round(inc.confidence * 100, 1),
            "detectedObject": inc.details.get("weapon_class") or
                              inc.details.get("zone") or
                              inc.incident_type.replace("_", " ").title(),
            "description":  summary,
            "incidentTime": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "imagePath":    screenshot_path or "",
            "trackIds":     inc.track_ids,
            "details":      str(inc.details),
        }
        # Fire-and-forget in background thread
        t = threading.Thread(target=self._post, args=(payload,), daemon=True)
        t.start()

    def _post(self, payload: dict):
        try:
            r = self._session.post(
                f"{self.backend_url}/api/incidents",
                json=payload,
                timeout=3,
            )
            if r.status_code == 200:
                pass   # success, silent
            else:
                print(f"[Bridge] Backend returned {r.status_code}: {r.text[:80]}")
        except requests.exceptions.ConnectionError:
            if self._ok is not False:
                print("[Bridge] Backend not reachable (localhost:8080). "
                      "Start Spring Boot to enable live dashboard sync.")
            self._ok = False
        except Exception as e:
            print(f"[Bridge] Send error: {e}")
