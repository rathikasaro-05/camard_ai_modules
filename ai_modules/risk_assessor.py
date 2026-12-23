"""
risk_assessor.py
Risk assessment module for CAMARD AI.
Assigns severity levels (Low / Medium / High / Critical) to incidents
based on incident type, detection confidence, and context.
"""

from dataclasses import dataclass
from typing import Dict
from .threat_classifier import Incident


# ------------------------------------------------------------------ #
# Severity constants
# ------------------------------------------------------------------ #

LOW = "Low"
MEDIUM = "Medium"
HIGH = "High"
CRITICAL = "Critical"


# Base severity per incident type (before confidence adjustment)
_BASE_SEVERITY: Dict[str, str] = {
    "weapon_presence":    CRITICAL,
    "fighting":           HIGH,
    "unauthorized_access": HIGH,
    "theft":              HIGH,
    "falling":            MEDIUM,
    "loitering":          LOW,
}

# Severity ladder for up/down adjustments
_LADDER = [LOW, MEDIUM, HIGH, CRITICAL]


@dataclass
class RiskResult:
    """Risk assessment output for one incident."""
    incident: Incident
    severity: str         # Low / Medium / High / Critical
    score: float          # 0.0–1.0 numerical risk score
    reason: str           # human-readable rationale


class RiskAssessor:
    """
    Evaluates incidents and assigns severity levels.

    Usage:
        assessor = RiskAssessor()
        risk_results = assessor.assess(incidents)
    """

    # Confidence thresholds that adjust severity one level up/down
    HIGH_CONFIDENCE = 0.75
    LOW_CONFIDENCE = 0.4

    def assess(self, incidents: list) -> list:
        """
        Args:
            incidents: List of Incident objects from ThreatClassifier.

        Returns:
            List of RiskResult objects.
        """
        results = []
        for inc in incidents:
            results.append(self._assess_one(inc))
        return results

    def _assess_one(self, inc: Incident) -> RiskResult:
        base = _BASE_SEVERITY.get(inc.incident_type, MEDIUM)
        idx = _LADDER.index(base)
        reason_parts = [f"Base severity for {inc.incident_type}: {base}."]

        # Adjust by confidence
        if inc.confidence >= self.HIGH_CONFIDENCE:
            idx = min(idx + 1, len(_LADDER) - 1)
            reason_parts.append(f"Confidence {inc.confidence:.0%} raised severity.")
        elif inc.confidence < self.LOW_CONFIDENCE:
            idx = max(idx - 1, 0)
            reason_parts.append(f"Confidence {inc.confidence:.0%} lowered severity.")

        # Context-based adjustments
        if inc.incident_type == "weapon_presence":
            reason_parts.append("Weapon detected – always at least Critical.")
            idx = len(_LADDER) - 1  # force Critical

        if inc.incident_type == "unauthorized_access":
            zone = inc.details.get("zone", "")
            if "server" in zone.lower() or "vault" in zone.lower():
                idx = len(_LADDER) - 1
                reason_parts.append("High-value zone breach – Critical.")

        if inc.incident_type == "loitering":
            dwell = inc.details.get("dwell_seconds", 0)
            if dwell > 120:
                idx = min(idx + 1, len(_LADDER) - 1)
                reason_parts.append(f"Dwell time {dwell:.0f}s is long.")

        severity = _LADDER[idx]
        score = self._severity_to_score(severity, inc.confidence)

        return RiskResult(
            incident=inc,
            severity=severity,
            score=round(score, 3),
            reason=" ".join(reason_parts),
        )

    @staticmethod
    def _severity_to_score(severity: str, confidence: float) -> float:
        """Map severity label + confidence to a 0–1 score."""
        base_scores = {LOW: 0.2, MEDIUM: 0.5, HIGH: 0.75, CRITICAL: 1.0}
        base = base_scores.get(severity, 0.5)
        # Blend 70% severity base + 30% confidence
        return 0.7 * base + 0.3 * confidence
