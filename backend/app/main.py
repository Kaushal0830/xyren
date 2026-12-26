"""FastAPI server for the AI Network Traffic Anomaly Detector.

Design highlights:
- Detection (/api/predict, /api/replay/batch) runs exclusively on XGBoost (<1 ms/flow).
- Explanation (/api/explain) runs asynchronously on the constrained LLM layer,
  returning strictly two lines (what happened + analyst action) and NEVER making
  the detection decision.
- /api/analyze orchestrates both while preserving strict structural separation
  between `detection` and `explanation` in the response payload.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is importable even if launched outside the project root
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import settings
from backend.app.detector import TrafficDetector
from backend.app.explainer import AlertExplainer
from backend.app.notifier import EmailAlertNotifier
from backend.app.replay import ReplayStore
from backend.app.schemas import (
    AlertExplanation,
    AnalyzeRequest,
    AnalyzeResponse,
    CsvIngestRequest,
    CsvIngestResponse,
    DetectionResult,
    EmailAlertRequest,
    EmailAlertResponse,
    EmailDispatchRecord,
    EmailStatusResponse,
    ExplainRequest,
    HealthResponse,
    PredictRequest,
    ReplayBatchResponse,
    StreamSummary,
)


class AppState:
    detector: TrafficDetector | None = None
    explainer: AlertExplainer | None = None
    replay_store: ReplayStore | None = None
    notifier: EmailAlertNotifier | None = None


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    artifacts_path = settings.artifacts_path
    state.detector = TrafficDetector(artifacts_path)
    state.explainer = AlertExplainer(settings)
    state.replay_store = ReplayStore(artifacts_path / "replay_flows.jsonl")
    state.notifier = EmailAlertNotifier(settings)
    yield


app = FastAPI(
    title="Xyren NDR — AI Network Traffic Anomaly Detector",
    description=(
        "Hybrid network intrusion detection system: XGBoost performs deterministic, "
        "sub-millisecond tabular flow classification, while a constrained LLM layer "
        "explains flagged alerts and recommends SOC analyst actions."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_detector() -> TrafficDetector:
    if state.detector is None:
        raise HTTPException(status_code=503, detail="Detection model is not loaded.")
    return state.detector


def _require_explainer() -> AlertExplainer:
    if state.explainer is None:
        raise HTTPException(status_code=503, detail="Explanation service is not initialized.")
    return state.explainer


def _require_replay() -> ReplayStore:
    if state.replay_store is None:
        raise HTTPException(status_code=503, detail="Replay store is not initialized.")
    return state.replay_store


def _require_notifier() -> EmailAlertNotifier:
    if state.notifier is None:
        raise HTTPException(status_code=503, detail="Email notifier is not initialized.")
    return state.notifier


_FRONTEND_DIST = Path(_REPO_ROOT) / "frontend" / "dist"
_FRONTEND_INDEX = _FRONTEND_DIST / "index.html"
_FRONTEND_ASSETS = _FRONTEND_DIST / "assets"

if _FRONTEND_ASSETS.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_FRONTEND_ASSETS)), name="frontend-assets")


@app.get("/", response_model=None)
async def root() -> FileResponse | dict[str, str]:
    if _FRONTEND_INDEX.is_file():
        return FileResponse(str(_FRONTEND_INDEX))
    return {
        "service": "Xyren NDR — Network Traffic Anomaly Detector",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    detector = _require_detector()
    explainer = _require_explainer()
    replay_store = _require_replay()
    notifier = _require_notifier()
    provider = explainer.active_provider
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=detector.model_version,
        dataset_kind=detector.dataset_kind,
        feature_count=len(detector.feature_names),
        thresholds=detector.thresholds,
        llm_provider=provider,
        llm_mode="live_llm" if provider in ("openai", "gemini", "anthropic") else "fallback_template",
        email_mode=notifier.delivery_mode,  # type: ignore[arg-type]
        email_default_recipient=settings.alert_email_to.strip(),
        replay_flows_available=replay_store.total_flows,
        artifacts_dir=str(detector.artifacts_dir),
        extra={"llm_model": explainer.active_model},
    )


@app.get("/api/metrics")
async def get_metrics() -> dict[str, Any]:
    """Return held-out evaluation metrics, confusion matrix, and false-positive analysis."""
    detector = _require_detector()
    return {
        "model_version": detector.model_version,
        "metadata": detector.metadata,
        "metrics": detector.metrics_data,
        "false_positive_analysis": detector.fp_analysis_data,
    }


@app.post("/api/predict", response_model=DetectionResult)
async def predict_flow(req: PredictRequest) -> DetectionResult:
    """XGBoost-only classification endpoint (zero LLM involvement)."""
    detector = _require_detector()
    return detector.predict_one(req.features, include_shap=req.include_shap)


@app.post("/api/explain", response_model=AlertExplanation)
async def explain_alert(req: ExplainRequest) -> AlertExplanation:
    """Constrained LLM explanation endpoint (strictly two lines; never classifies)."""
    explainer = _require_explainer()
    return await explainer.explain(req)


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_flow(req: AnalyzeRequest) -> AnalyzeResponse:
    """Run XGBoost detection first, then conditionally call the LLM explanation layer."""
    detector = _require_detector()
    explainer = _require_explainer()

    detection = detector.predict_one(req.features, include_shap=True)
    explanation: AlertExplanation | None = None
    if detection.is_attack or req.explain_benign:
        explanation = await explainer.explain(
            ExplainRequest(
                predicted_class=detection.predicted_class,
                confidence=detection.confidence,
                features=req.features,
                top_feature_contributions=detection.top_feature_contributions,
                context=req.context,
                bypass_cache=req.bypass_cache,
            )
        )

    return AnalyzeResponse(
        context=req.context,
        detection=detection,
        explanation=explanation,
    )


@app.get("/api/replay/streams", response_model=list[StreamSummary])
async def replay_streams() -> list[StreamSummary]:
    """List all built-in held-out traffic scenarios plus any uploaded custom CSV stream."""
    replay_store = _require_replay()
    return replay_store.list_streams()


@app.post("/api/replay/shuffle", response_model=StreamSummary)
async def replay_shuffle() -> StreamSummary:
    """Generate a freshly shuffled unseen flow ordering for `randomized_live`."""
    replay_store = _require_replay()
    return replay_store.shuffle_randomized_stream()


@app.get("/api/replay/info")
async def replay_info(stream: str = Query("heldout_mixed")) -> dict[str, Any]:
    replay_store = _require_replay()
    return replay_store.info(stream_id=stream)


@app.get("/api/replay/batch", response_model=ReplayBatchResponse)
async def replay_batch(
    offset: int = Query(0, ge=0),
    limit: int = Query(8, ge=1, le=50),
    stream: str = Query("heldout_mixed"),
) -> ReplayBatchResponse:
    """Replay chronological or scenario-specific CICIDS2017 flows with live XGBoost inference."""
    detector = _require_detector()
    replay_store = _require_replay()
    return replay_store.get_batch(offset=offset, limit=limit, detector=detector, stream_id=stream)


@app.post("/api/ingest/csv", response_model=CsvIngestResponse)
async def ingest_raw_csv(req: CsvIngestRequest) -> CsvIngestResponse:
    """Clean and load any raw CICIDS2017-schema CSV into the live `uploaded_csv` replay stream."""
    detector = _require_detector()
    replay_store = _require_replay()
    try:
        return replay_store.ingest_raw_csv(
            filename=req.filename,
            csv_text=req.csv_text,
            feature_names=detector.feature_names,
            max_rows=req.max_rows,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/ingest/sample-csv", response_class=PlainTextResponse)
async def download_sample_raw_csv() -> PlainTextResponse:
    """Return a downloadable 45-row raw CICIDS2017 CSV (with quirks) for live upload demos."""
    detector = _require_detector()
    replay_store = _require_replay()
    csv_body = replay_store.build_sample_raw_csv(detector.feature_names, n_rows=40)
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="xyren_raw_cicids_sample.csv"'},
    )


@app.get("/api/alerts/email/status", response_model=EmailStatusResponse)
async def email_alert_status() -> EmailStatusResponse:
    """Return SMTP readiness, cooldown configuration, and recent email dispatch log."""
    notifier = _require_notifier()
    return notifier.status()


@app.get("/api/alerts/email/history", response_model=list[EmailDispatchRecord])
async def email_alert_history() -> list[EmailDispatchRecord]:
    """Return recent attack email dispatches (sent, simulated, throttled, failed)."""
    notifier = _require_notifier()
    return notifier.history()


@app.post("/api/alerts/email/send", response_model=EmailAlertResponse)
async def send_email_alert(req: EmailAlertRequest) -> EmailAlertResponse:
    """Dispatch an attack notification email (live SMTP or transparent dry-run simulation)."""
    notifier = _require_notifier()
    return await notifier.send_alert(req)
