"""
llm_summarizer.py
LLM-based incident summarization module for CAMARD AI.
Converts structured incident + risk data into plain-English summaries.

Supports:
  - Groq API (Qwen 27B, free tier) when GROQ_API_KEY is set.
  - OpenAI API (GPT-4o-mini) when OPENAI_API_KEY is set (fallback).
  - Rule-based fallback when no API key is available (zero cost, zero latency).
"""

import os
import time
from typing import Optional
from .threat_classifier import Incident
from .risk_assessor import RiskResult


_INCIDENT_LABELS = {
    "fighting":           "Physical Fight",
    "falling":            "Person Fallen",
    "weapon_presence":    "Weapon Detected",
    "loitering":          "Suspicious Loitering",
    "theft":              "Possible Theft",
    "unauthorized_access": "Unauthorized Area Access",
}


class LLMSummarizer:
    """
    Generates natural-language incident summaries.

    Usage:
        summarizer = LLMSummarizer()
        text = summarizer.summarize(risk_result)
    """

    def __init__(self,
                 model: str = "qwen/qwen3.8-27b",
                 use_llm: Optional[bool] = None):
        """
        Args:
            model: Groq model name (default: qwen/qwen3.8-27b).
            use_llm: Force True/False. Auto-detects from GROQ_API_KEY when None.
        """
        self.model = model
        self._client = None
        self._backend = None

        groq_key  = os.getenv("GROQ_API_KEY", "")
        openai_key = os.getenv("OPENAI_API_KEY", "")

        if use_llm is None:
            self._use_llm = bool(groq_key or openai_key)
        else:
            self._use_llm = use_llm

        if self._use_llm:
            if groq_key:
                try:
                    from groq import Groq
                    self._client = Groq(api_key=groq_key)
                    self._backend = "groq"
                    print("[LLMSummarizer] Using Groq (free) — model:", self.model)
                except Exception:
                    pass
            if self._client is None and openai_key:
                try:
                    from openai import OpenAI
                    self._client = OpenAI(api_key=openai_key)
                    self._backend = "openai"
                    self.model = "gpt-4o-mini"
                    print("[LLMSummarizer] Using OpenAI — model:", self.model)
                except Exception:
                    pass
            if self._client is None:
                self._use_llm = False
                print("[LLMSummarizer] No LLM client available, using rule-based.")

    def summarize(self, risk_result: RiskResult) -> str:
        """
        Generate a one-paragraph summary for a risk result.

        Args:
            risk_result: Output from RiskAssessor.

        Returns:
            Plain-English summary string.
        """
        if self._use_llm and self._client:
            return self._llm_summary(risk_result)
        return self._rule_based_summary(risk_result)

    def summarize_batch(self, risk_results: list) -> list:
        """
        Summarize a list of RiskResult objects.

        Returns:
            List of dicts: {'incident_type', 'severity', 'score', 'summary'}
        """
        output = []
        for rr in risk_results:
            summary = self.summarize(rr)
            output.append({
                "incident_type": rr.incident.incident_type,
                "severity": rr.severity,
                "score": rr.score,
                "camera": rr.incident.location,
                "timestamp": rr.incident.timestamp,
                "summary": summary,
            })
        return output

    # ------------------------------------------------------------------ #
    # Private methods
    # ------------------------------------------------------------------ #

    def _llm_summary(self, rr: RiskResult) -> str:
        """Call OpenAI to generate a summary."""
        inc = rr.incident
        prompt = (
            "You are a security analyst assistant for a smart surveillance system.\n"
            "Write ONE concise paragraph (2–3 sentences) summarising the following "
            "security incident for a security officer. Be factual, professional, and clear.\n\n"
            f"Incident type: {_INCIDENT_LABELS.get(inc.incident_type, inc.incident_type)}\n"
            f"Camera / Location: {inc.location}\n"
            f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(inc.timestamp))}\n"
            f"Detection confidence: {inc.confidence:.0%}\n"
            f"Risk severity: {rr.severity} (score {rr.score:.2f})\n"
            f"Assessment reason: {rr.reason}\n"
            f"Additional details: {inc.details}\n"
        )
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.3,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return self._rule_based_summary(rr) + f" [LLM error: {e}]"

    @staticmethod
    def _rule_based_summary(rr: RiskResult) -> str:
        """Template-based summary – no API key required."""
        inc = rr.incident
        label = _INCIDENT_LABELS.get(inc.incident_type, inc.incident_type)
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(inc.timestamp))
        conf_pct = f"{inc.confidence:.0%}"
        ids = ", ".join(str(i) for i in inc.track_ids) if inc.track_ids else "unknown"

        templates = {
            "weapon_presence": (
                f"[{rr.severity}] A weapon ({inc.details.get('weapon_class', 'unknown type')}) "
                f"was detected at {inc.location} on {ts} with {conf_pct} confidence. "
                f"Immediate security response is recommended."
            ),
            "fighting": (
                f"[{rr.severity}] A physical altercation was detected at {inc.location} on {ts} "
                f"involving track ID(s) {ids} with {conf_pct} confidence. "
                f"Security personnel should respond immediately."
            ),
            "falling": (
                f"[{rr.severity}] A person (track {ids}) appears to have fallen at {inc.location} "
                f"on {ts} (spine angle {inc.details.get('spine_angle', '?')}°). "
                f"Medical or security assistance may be required."
            ),
            "loitering": (
                f"[{rr.severity}] Suspicious loitering detected at {inc.location} on {ts}. "
                f"Track ID {ids} has been present for "
                f"{inc.details.get('dwell_seconds', '?')} seconds. "
                f"Monitor the situation or dispatch personnel."
            ),
            "theft": (
                f"[{rr.severity}] A possible theft was recorded at {inc.location} on {ts}. "
                f"Object(s) {inc.details.get('missing_objects', [])} disappeared near track {ids}. "
                f"Review footage and alert security."
            ),
            "unauthorized_access": (
                f"[{rr.severity}] Unauthorized access to zone "
                f"'{inc.details.get('zone', 'restricted area')}' detected at {inc.location} on {ts}. "
                f"Track {ids} entered the restricted area. Immediate investigation required."
            ),
        }
        return templates.get(
            inc.incident_type,
            f"[{rr.severity}] {label} detected at {inc.location} on {ts} "
            f"with {conf_pct} confidence. {rr.reason}",
        )
