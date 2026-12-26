"""Automated tests for CICIDS2017 cleaning, XGBoost inference, LLM constraints, and FastAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

from backend.app.explainer import parse_strict_two_lines
from backend.app.main import app
from ml.data_loader import load_and_clean_cicids
from ml.generate_sample_data import generate_cicids_sample_csv
from ml.inference_utils import apply_class_thresholds
from ml.schema import IDENTIFIER_AND_LEAKAGE_COLUMNS


def test_cicids_cleaning_removes_quirks_and_leakage(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    generate_cicids_sample_csv(csv_path, n_samples=1200, seed=7)

    bundle = load_and_clean_cicids(csv_path, split_strategy="auto", random_state=7)
    report = bundle.cleaning_report

    # Verified quirks were caught and cleaned
    assert report["dropped_nan_or_inf_rows"] > 0
    assert report["dropped_negative_duration_or_rate_rows"] > 0
    assert report["dropped_exact_duplicate_rows"] > 0
    assert "Fwd Header Length.1" in report["dropped_duplicate_columns"]
    assert len(report["dropped_zero_variance_columns"]) > 0

    # No identifier / leakage columns remain in feature matrix
    for col in IDENTIFIER_AND_LEAKAGE_COLUMNS:
        assert col not in bundle.feature_names

    # No NaN or Inf values remain in any split
    for frame in (bundle.X_train, bundle.X_val, bundle.X_test):
        arr = frame.to_numpy()
        assert np.isfinite(arr).all()

    # Time-aware chronological split selected when Timestamp exists
    assert report["split_strategy"] == "within_class_chronological_70_15_15"


def test_threshold_application_respects_per_class_cutoffs() -> None:
    probs = np.array(
        [
            [0.70, 0.20, 0.05, 0.05],  # None exceeds threshold -> BENIGN (0)
            [0.45, 0.42, 0.08, 0.05],  # DDoS 0.42 >= 0.40 -> DDoS (1)
            [0.35, 0.25, 0.30, 0.10],  # PortScan 0.30 < 0.50 -> BENIGN (0)
            [0.40, 0.10, 0.10, 0.40],  # BruteForce 0.40 >= 0.35 -> BruteForce (3)
        ]
    )
    thresholds = {"DDoS": 0.40, "PortScan": 0.50, "BruteForce": 0.35}
    preds = apply_class_thresholds(probs, thresholds)
    assert preds.tolist() == [0, 1, 0, 3]


def test_strict_two_line_parser_enforces_contract() -> None:
    raw = (
        "Sure, here is the summary:\n"
        "What happened: High SYN packet burst with zero backward replies.\n"
        "Analyst action: Check SYN backlog on destination VIP and apply rate limiting.\n"
        "Extra line that must be ignored."
    )
    parsed = parse_strict_two_lines(raw)
    assert parsed is not None
    what, action = parsed
    assert what == "High SYN packet burst with zero backward replies."
    assert action == "Check SYN backlog on destination VIP and apply rate limiting."
    assert "\n" not in what
    assert "\n" not in action


def test_fastapi_endpoints_separate_detection_and_explanation() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["model_loaded"] is True
        assert h_json["replay_flows_available"] > 0

        batch_resp = client.get("/api/replay/batch?offset=0&limit=10")
        assert batch_resp.status_code == 200
        batch = batch_resp.json()
        assert batch["returned"] == 10

        sample_flow = batch["flows"][0]
        # Detection-only endpoint
        pred_resp = client.post("/api/predict", json={"features": sample_flow["features"]})
        assert pred_resp.status_code == 200
        det = pred_resp.json()
        assert det["decided_by"] == "xgboost_classifier"
        assert det["predicted_class"] in ("BENIGN", "DDoS", "PortScan", "BruteForce")

        # Explanation-only endpoint (strictly two lines, no classification decision)
        exp_resp = client.post(
            "/api/explain",
            json={
                "predicted_class": "DDoS",
                "confidence": 0.94,
                "features": sample_flow["features"],
                "top_feature_contributions": det["top_feature_contributions"],
            },
        )
        assert exp_resp.status_code == 200
        exp = exp_resp.json()
        assert exp["role"] == "explain_and_recommend_only"
        assert isinstance(exp["what_happened"], str) and len(exp["what_happened"]) > 10
        assert isinstance(exp["analyst_action"], str) and len(exp["analyst_action"]) > 10
        assert "\n" not in exp["what_happened"]
        assert "\n" not in exp["analyst_action"]

        # Combined /api/analyze maintains explicit separation
        an_resp = client.post(
            "/api/analyze",
            json={"features": sample_flow["features"], "explain_benign": True},
        )
        assert an_resp.status_code == 200
        an = an_resp.json()
        assert an["detection"]["decided_by"] == "xgboost_classifier"
        assert an["explanation"]["role"] == "explain_and_recommend_only"

        # Metrics endpoint includes confusion matrix & false positive analysis
        m_resp = client.get("/api/metrics")
        assert m_resp.status_code == 200
        m = m_resp.json()
        assert "production_model" in m["metrics"]
        assert "confusion_matrix" in m["metrics"]["production_model"]
        assert "by_predicted_attack" in m["false_positive_analysis"]


def test_email_alert_notification_and_cooldown() -> None:
    with TestClient(app) as client:
        status_resp = client.get("/api/alerts/email/status")
        assert status_resp.status_code == 200
        st = status_resp.json()
        assert st["delivery_mode"] in ("resend_api", "smtp_live", "simulated_dry_run")

        fake_attack = {
            "decided_by": "xgboost_classifier",
            "model_version": "xgb-test",
            "predicted_class": "DDoS",
            "is_attack": True,
            "confidence": 0.96,
            "probabilities": {"BENIGN": 0.02, "DDoS": 0.96, "PortScan": 0.01, "BruteForce": 0.01},
            "applied_threshold": 0.80,
            "top_feature_contributions": [
                {
                    "feature": "Down/Up Ratio",
                    "value": 0.0,
                    "shap_contribution": 1.65,
                    "direction": "increases_risk",
                    "description": "ratio of download to upload packets",
                }
            ],
            "inference_latency_ms": 0.8,
        }
        fake_explanation = {
            "role": "explain_and_recommend_only",
            "what_happened": "Half-open SYN flood burst detected with zero backward replies.",
            "analyst_action": "Enable SYN cookies and rate-limit offending ingress prefixes.",
            "provider": "template",
            "model": "deterministic-soc-template-v1",
            "source": "fallback_template",
            "latency_ms": 0.2,
            "cached": False,
        }

        # Invalid recipient fails cleanly
        bad_resp = client.post(
            "/api/alerts/email/send",
            json={
                "recipient": "not-an-email",
                "detection": fake_attack,
                "explanation": fake_explanation,
                "features": {"SYN Flag Count": 1, "Total Fwd Packets": 12},
                "force": False,
            },
        )
        assert bad_resp.status_code == 200
        assert bad_resp.json()["status"] == "failed"

        # Valid auto-dispatch succeeds (simulated dry-run when SMTP_HOST unset)
        first_resp = client.post(
            "/api/alerts/email/send",
            json={
                "recipient": "soc@xyren.dev",
                "detection": fake_attack,
                "explanation": fake_explanation,
                "features": {"SYN Flag Count": 1, "Total Fwd Packets": 12},
                "force": False,
            },
        )
        assert first_resp.status_code == 200
        first = first_resp.json()
        assert first["status"] in ("sent", "simulated")
        assert "[XYREN NDR][CRITICAL] DDoS Alert" in first["subject"]
        assert "Half-open SYN flood burst" in first["body_preview"]

        # Immediate second auto-dispatch for same class is throttled by cooldown
        second_resp = client.post(
            "/api/alerts/email/send",
            json={
                "recipient": "soc@xyren.dev",
                "detection": fake_attack,
                "explanation": fake_explanation,
                "features": {"SYN Flag Count": 1, "Total Fwd Packets": 12},
                "force": False,
            },
        )
        assert second_resp.status_code == 200
        assert second_resp.json()["status"] == "throttled"

        # Manual escalation with force=True bypasses cooldown
        forced_resp = client.post(
            "/api/alerts/email/send",
            json={
                "recipient": "soc@xyren.dev",
                "detection": fake_attack,
                "explanation": fake_explanation,
                "features": {"SYN Flag Count": 1, "Total Fwd Packets": 12},
                "force": True,
            },
        )
        assert forced_resp.status_code == 200
        assert forced_resp.json()["status"] in ("sent", "simulated")

        # History endpoint records dispatches
        hist_resp = client.get("/api/alerts/email/history")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()) >= 2


def test_multistream_replay_and_raw_csv_ingestion() -> None:
    with TestClient(app) as client:
        # 1. Built-in scenario streams exist
        streams_resp = client.get("/api/replay/streams")
        assert streams_resp.status_code == 200
        stream_ids = {s["id"] for s in streams_resp.json()}
        assert {"heldout_mixed", "ddos_wave", "portscan_sweep", "bruteforce_campaign", "randomized_live"}.issubset(
            stream_ids
        )

        # 2. Scenario stream returns real scored flows
        ddos_batch = client.get("/api/replay/batch?offset=0&limit=10&stream=ddos_wave")
        assert ddos_batch.status_code == 200
        assert ddos_batch.json()["stream_id"] == "ddos_wave"
        assert ddos_batch.json()["returned"] == 10

        # 3. Shuffle endpoint generates a fresh randomized stream
        shuf = client.post("/api/replay/shuffle")
        assert shuf.status_code == 200
        assert shuf.json()["id"] == "randomized_live"
        assert shuf.json()["total_flows"] > 0

        # 4. Download raw quirked sample CSV and ingest it live via /api/ingest/csv
        sample_resp = client.get("/api/ingest/sample-csv")
        assert sample_resp.status_code == 200
        raw_csv = sample_resp.text
        assert "Fwd Header Length.1" in raw_csv

        ingest_resp = client.post(
            "/api/ingest/csv",
            json={"filename": "demo_interview.csv", "csv_text": raw_csv, "max_rows": 500},
        )
        assert ingest_resp.status_code == 200
        rep = ingest_resp.json()
        assert rep["stream_id"] == "uploaded_csv"
        assert rep["dropped_inf_nan_rows"] >= 2
        assert rep["dropped_negative_rows"] >= 1
        assert rep["dropped_duplicate_rows"] >= 2
        assert "Source IP" in rep["dropped_identifier_columns"]
        assert rep["clean_flows"] > 0

        # 5. Uploaded stream is immediately replayable
        up_batch = client.get("/api/replay/batch?offset=0&limit=8&stream=uploaded_csv")
        assert up_batch.status_code == 200
        assert up_batch.json()["stream_id"] == "uploaded_csv"
        assert up_batch.json()["returned"] == 8
