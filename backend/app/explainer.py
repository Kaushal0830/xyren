"""Constrained LLM Explanation Layer for network intrusion alerts.

Architectural Boundary:
- This module NEVER classifies traffic or decides whether an alert is real.
- It receives an already-decided `predicted_class` + flow telemetry + TreeSHAP
  feature drivers from XGBoost, and returns STRICTLY TWO LINES:
    1. `what_happened`: concise technical summary grounded in the flow features.
    2. `analyst_action`: concise, actionable SOC triage/mitigation next step.
- Supports OpenAI, Google Gemini, and Anthropic via lightweight async HTTP calls,
  with a transparent deterministic template fallback when no API key is set or
  if an upstream LLM call fails.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

import httpx

from backend.app.config import Settings
from backend.app.schemas import AlertExplanation, ExplainRequest

SYSTEM_PROMPT = (
    "You are a senior Network Security Operations Center (SOC) analyst assistant.\n"
    "STRICT CONSTRAINTS:\n"
    "1. An upstream XGBoost ML detector has ALREADY made the classification decision. "
    "You MUST NOT re-classify the flow, override the label, or debate whether it is an attack.\n"
    "2. Your ONLY job is to explain what the flow telemetry indicates and recommend one concrete analyst action.\n"
    "3. Output EXACTLY TWO LINES in plain text (no markdown, no bullets, no extra lines):\n"
    "What happened: <one concise technical sentence referencing the key flow features>\n"
    "Analyst action: <one concise, concrete SOC triage or mitigation step>"
)

# Curated subset of high-signal CICIDS2017 features sent to the LLM so prompts stay compact & focused
KEY_CONTEXT_FEATURES: list[str] = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "FIN Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
]


def _build_user_prompt(req: ExplainRequest) -> str:
    """Build a compact, grounded prompt from the XGBoost output and flow telemetry."""
    selected_feats = {
        k: round(float(req.features[k]), 3)
        for k in KEY_CONTEXT_FEATURES
        if k in req.features
    }
    drivers = [
        {
            "feature": d.feature,
            "value": d.value,
            "shap": d.shap_contribution,
            "meaning": d.description,
        }
        for d in req.top_feature_contributions[:5]
    ]
    payload = {
        "upstream_ml_decision": {
            "predicted_class": req.predicted_class,
            "confidence": round(req.confidence, 4),
        },
        "top_xgboost_shap_drivers": drivers,
        "key_flow_features": selected_feats,
    }
    return (
        "Explain this flagged network flow and recommend an analyst action in EXACTLY two lines.\n"
        f"Telemetry JSON:\n{json.dumps(payload, indent=2)}"
    )


def _clean_line(text: str, prefix_pattern: str) -> str:
    """Strip markdown emphasis, numbering, and label prefixes from one line."""
    cleaned = text.strip()
    cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "")
    cleaned = re.sub(prefix_pattern, "", cleaned, flags=re.IGNORECASE).strip()
    return " ".join(cleaned.split())


def parse_strict_two_lines(raw_text: str) -> tuple[str, str] | None:
    """Enforce the exact two-line contract on raw LLM responses."""
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None

    # Prefer explicitly prefixed lines if the model emitted any preamble
    what_line = None
    action_line = None
    for ln in lines:
        lower = ln.lower().replace("**", "").lstrip("-*0123456789. )")
        if lower.startswith("what happened:") and what_line is None:
            what_line = _clean_line(ln, r"^what happened\s*:\s*")
        elif (
            lower.startswith("analyst action:")
            or lower.startswith("what the analyst should do:")
            or lower.startswith("recommended action:")
            or lower.startswith("action:")
        ) and action_line is None:
            action_line = _clean_line(
                ln,
                r"^(analyst action|what the analyst should do|recommended action|action)\s*:\s*",
            )

    if what_line and action_line:
        return what_line, action_line

    # Otherwise take the first two non-empty lines and clean them
    first = _clean_line(lines[0], r"^what happened\s*:\s*")
    second = _clean_line(
        lines[1],
        r"^(analyst action|what the analyst should do|recommended action|action)\s*:\s*",
    )
    if not first or not second:
        return None
    return first, second


def _build_fallback_explanation(req: ExplainRequest) -> tuple[str, str]:
    """Deterministic, telemetry-grounded two-line fallback when no live LLM is configured."""
    f = req.features
    cls = req.predicted_class
    dur_ms = float(f.get("Flow Duration", 0.0)) / 1000.0
    fwd_pkts = int(round(float(f.get("Total Fwd Packets", 0.0))))
    bwd_pkts = int(round(float(f.get("Total Backward Packets", 0.0))))
    pkt_rate = float(f.get("Flow Packets/s", 0.0))
    fwd_mean = float(f.get("Fwd Packet Length Mean", 0.0))
    bwd_mean = float(f.get("Bwd Packet Length Mean", 0.0))
    syn = int(round(float(f.get("SYN Flag Count", 0.0))))
    rst = int(round(float(f.get("RST Flag Count", 0.0))))
    psh = int(round(float(f.get("PSH Flag Count", 0.0))))
    ack = int(round(float(f.get("ACK Flag Count", 0.0))))
    down_up = float(f.get("Down/Up Ratio", 0.0))

    top_driver = (
        f"{req.top_feature_contributions[0].feature}={req.top_feature_contributions[0].value:g}"
        if req.top_feature_contributions
        else f"Flow Packets/s={pkt_rate:.1f}"
    )

    if cls == "DDoS":
        if syn >= 1 and bwd_pkts <= 1 and ack == 0:
            what = (
                f"Flagged as DDoS ({req.confidence:.0%} confidence) due to a half-open SYN-flood pattern: "
                f"{fwd_pkts} forward packets with SYN={syn}, ACK={ack}, only {bwd_pkts} backward replies, "
                f"and {pkt_rate:,.0f} pkt/s (top signal: {top_driver})."
            )
            action = (
                "Verify SYN-queue utilization and aggregate half-open flow counts toward this destination VIP; "
                "enable SYN cookies and rate-limit or scrub offending ingress prefixes if volumetric flood is confirmed."
            )
        else:
            what = (
                f"Flagged as DDoS ({req.confidence:.0%} confidence) based on an asymmetric high-rate burst "
                f"({fwd_pkts} fwd vs {bwd_pkts} bwd packets, {pkt_rate:,.0f} pkt/s, mean fwd size {fwd_mean:.0f} B; "
                f"top signal: {top_driver})."
            )
            action = (
                "Check whether this destination is experiencing concurrent multi-source traffic spikes and rule out "
                "authorized CDN or backup transfers before applying upstream rate-limiting or WAF mitigation."
            )
    elif cls == "PortScan":
        what = (
            f"Flagged as PortScan ({req.confidence:.0%} confidence) due to an ultra-short low-payload probe "
            f"({dur_ms:.2f} ms duration, {fwd_pkts} fwd / {bwd_pkts} bwd packets, SYN={syn}, RST={rst}, "
            f"mean fwd payload {fwd_mean:.0f} B; top signal: {top_driver})."
        )
        action = (
            "Query NetFlow/IPFIX over the last 60 seconds for distinct destination ports contacted by this source IP, "
            "and block or quarantine the host if it is not an authorized health checker or vulnerability scanner."
        )
    elif cls == "BruteForce":
        what = (
            f"Flagged as BruteForce ({req.confidence:.0%} confidence) due to a structured bidirectional authentication-like "
            f"exchange ({fwd_pkts} fwd / {bwd_pkts} bwd packets, PSH={psh}, ACK={ack}, Down/Up={down_up:.2f}, "
            f"mean packet sizes {fwd_mean:.0f}/{bwd_mean:.0f} B; top signal: {top_driver})."
        )
        action = (
            "Correlate this source against SSH/FTP/IAM authentication logs for repeated login failures, and enforce "
            "fail2ban/IP rate-limiting or credential rotation if unauthorized brute-force attempts are confirmed."
        )
    else:
        what = (
            f"Classified as BENIGN ({req.confidence:.0%} confidence) with normal bidirectional exchange "
            f"({fwd_pkts} fwd / {bwd_pkts} bwd packets over {dur_ms:.1f} ms; top signal: {top_driver})."
        )
        action = (
            "No immediate mitigation required; continue passive baseline monitoring unless correlated with host-level anomalies."
        )

    return what, action


class AlertExplainer:
    """Async explanation layer supporting OpenAI, Gemini, Anthropic, and deterministic fallback."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self._cache: dict[str, AlertExplanation] = {}

    @property
    def active_provider(self) -> str:
        return self.cfg.resolved_llm_provider()

    @property
    def active_model(self) -> str:
        prov = self.active_provider
        if prov == "openai":
            return self.cfg.openai_model
        if prov == "gemini":
            return self.cfg.gemini_model
        if prov == "anthropic":
            return self.cfg.anthropic_model
        return "deterministic-soc-template-v1"

    def _cache_key(self, req: ExplainRequest) -> str:
        sig = {
            "cls": req.predicted_class,
            "conf": round(req.confidence, 2),
            "drivers": [(d.feature, round(d.value, 1)) for d in req.top_feature_contributions[:4]],
            "flow_id": req.context.flow_id if req.context else "",
            "prov": self.active_provider,
        }
        return hashlib.sha256(json.dumps(sig, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    async def _call_openai(self, user_prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.openai_api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.cfg.openai_model,
            "temperature": 0.1,
            "max_tokens": 160,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=self.cfg.llm_timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])

    async def _call_gemini(self, user_prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.cfg.gemini_model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self.cfg.gemini_api_key,
            "Content-Type": "application/json",
        }
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 180,
            },
        }
        async with httpx.AsyncClient(timeout=self.cfg.llm_timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(str(p.get("text", "")) for p in parts)

    async def _call_anthropic(self, user_prompt: str) -> str:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.cfg.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.cfg.anthropic_model,
            "max_tokens": 160,
            "temperature": 0.1,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        async with httpx.AsyncClient(timeout=self.cfg.llm_timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            return "".join(
                str(block.get("text", ""))
                for block in data.get("content", [])
                if block.get("type") == "text"
            )

    async def explain(self, req: ExplainRequest) -> AlertExplanation:
        """Generate a strict two-line explanation for an XGBoost-flagged flow."""
        cache_key = self._cache_key(req)
        if not req.bypass_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return cached.model_copy(update={"cached": True, "latency_ms": 0.05})

        t0 = time.perf_counter()
        provider = self.active_provider
        user_prompt = _build_user_prompt(req)

        if provider in ("openai", "gemini", "anthropic"):
            try:
                if provider == "openai":
                    raw_text = await self._call_openai(user_prompt)
                elif provider == "gemini":
                    raw_text = await self._call_gemini(user_prompt)
                else:
                    raw_text = await self._call_anthropic(user_prompt)

                parsed = parse_strict_two_lines(raw_text)
                if parsed is not None:
                    what_happened, analyst_action = parsed
                    result = AlertExplanation(
                        what_happened=what_happened,
                        analyst_action=analyst_action,
                        provider=provider,
                        model=self.active_model,
                        source="live_llm",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        cached=False,
                    )
                    self._cache[cache_key] = result
                    return result
            except Exception:
                # Never stall or crash SOC alerting if external LLM API errors or times out
                pass

        what_happened, analyst_action = _build_fallback_explanation(req)
        result = AlertExplanation(
            what_happened=what_happened,
            analyst_action=analyst_action,
            provider="template" if provider == "template" else f"{provider}_fallback",
            model="deterministic-soc-template-v1",
            source="fallback_template",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cached=False,
        )
        self._cache[cache_key] = result
        return result
