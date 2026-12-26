"""Strict Pydantic contracts separating XGBoost detection from LLM explanation."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


AttackOrBenign = Literal["BENIGN", "DDoS", "PortScan", "BruteForce"]


class FlowContext(BaseModel):
    """Display-only network flow metadata. NEVER passed to the XGBoost classifier."""

    flow_id: str = "unknown"
    timestamp: str = ""
    src_ip: str = "redacted"
    dst_ip: str = "redacted"
    src_port: str = "n/a"
    dst_port: str = "n/a"
    source_file: str = "cicids2017"


class FeatureContribution(BaseModel):
    """Per-flow TreeSHAP contribution from XGBoost."""

    feature: str
    value: float
    shap_contribution: float
    direction: Literal["increases_risk", "decreases_risk"]
    description: str


class DetectionResult(BaseModel):
    """Authoritative detection output produced SOLELY by the XGBoost model."""

    decided_by: Literal["xgboost_classifier"] = "xgboost_classifier"
    model_version: str
    predicted_class: AttackOrBenign
    is_attack: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    applied_threshold: float | None = None
    top_feature_contributions: list[FeatureContribution] = Field(default_factory=list)
    inference_latency_ms: float


class AlertExplanation(BaseModel):
    """Strictly constrained two-line explanation produced by the LLM advisor layer.

    Contract:
    - Explains what happened and recommends analyst action ONLY.
    - Contains NO classification decision and NEVER overrides DetectionResult.
    """

    role: Literal["explain_and_recommend_only"] = "explain_and_recommend_only"
    what_happened: str
    analyst_action: str
    provider: str
    model: str
    source: Literal["live_llm", "fallback_template"]
    latency_ms: float
    cached: bool = False
    disclaimer: str = (
        "Explanation and response guidance only. Detection was made independently by XGBoost."
    )


class PredictRequest(BaseModel):
    features: dict[str, float]
    include_shap: bool = True


class ExplainRequest(BaseModel):
    predicted_class: AttackOrBenign
    confidence: float = Field(..., ge=0.0, le=1.0)
    features: dict[str, float]
    top_feature_contributions: list[FeatureContribution] = Field(default_factory=list)
    context: FlowContext | None = None
    bypass_cache: bool = False


class AnalyzeRequest(BaseModel):
    features: dict[str, float]
    context: FlowContext | None = None
    explain_benign: bool = False
    bypass_cache: bool = False


class AnalyzeResponse(BaseModel):
    """Explicitly separates model detection from LLM explanation at the schema level."""

    context: FlowContext | None = None
    detection: DetectionResult
    explanation: AlertExplanation | None = None


class ReplayFlowItem(BaseModel):
    seq_id: int
    context: FlowContext
    ground_truth: str
    raw_label: str
    features: dict[str, float]
    detection: DetectionResult


class ReplayBatchResponse(BaseModel):
    stream_id: str = "heldout_mixed"
    offset: int
    limit: int
    returned: int
    total_flows: int
    has_more: bool
    batch_inference_ms: float
    flows: list[ReplayFlowItem]


class StreamSummary(BaseModel):
    id: str
    name: str
    description: str
    total_flows: int
    ground_truth_counts: dict[str, int]
    is_custom: bool = False


class CsvIngestRequest(BaseModel):
    filename: str = "uploaded_flows.csv"
    csv_text: str = Field(..., min_length=10, max_length=5_500_000)
    max_rows: int = Field(default=1500, ge=1, le=2000)


class CsvIngestResponse(BaseModel):
    stream_id: str
    filename: str
    raw_rows: int
    clean_flows: int
    dropped_inf_nan_rows: int
    dropped_negative_rows: int
    dropped_duplicate_rows: int
    dropped_identifier_columns: list[str]
    matched_feature_count: int
    missing_features_defaulted: int
    has_ground_truth_labels: bool
    label_counts: dict[str, int]


EmailDeliveryMode = Literal["resend_api", "smtp_live", "simulated_dry_run"]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    dataset_kind: str
    feature_count: int
    thresholds: dict[str, float]
    llm_provider: str
    llm_mode: Literal["live_llm", "fallback_template"]
    email_mode: EmailDeliveryMode
    email_default_recipient: str = ""
    replay_flows_available: int
    artifacts_dir: str
    extra: dict[str, Any] = Field(default_factory=dict)


class EmailAlertRequest(BaseModel):
    recipient: str | None = None
    detection: DetectionResult
    explanation: AlertExplanation | None = None
    context: FlowContext | None = None
    features: dict[str, float] = Field(default_factory=dict)
    force: bool = False


class EmailDispatchRecord(BaseModel):
    sent_at_utc: str
    status: Literal["sent", "simulated", "throttled", "failed"]
    predicted_class: AttackOrBenign
    confidence: float
    recipient: str
    subject: str
    delivery_mode: EmailDeliveryMode
    flow_id: str = "unknown"


class EmailAlertResponse(BaseModel):
    status: Literal["sent", "simulated", "throttled", "skipped", "failed"]
    recipient: str
    subject: str
    body_preview: str
    delivery_mode: EmailDeliveryMode
    sent_at_utc: str
    cooldown_remaining_seconds: float | None = None
    detail: str


class EmailStatusResponse(BaseModel):
    smtp_configured: bool
    delivery_mode: EmailDeliveryMode
    default_recipient: str
    recipient_locked: bool = False
    from_email: str
    cooldown_seconds: int
    min_confidence: float
    sent_count: int
    recent_history: list[EmailDispatchRecord] = Field(default_factory=list)
