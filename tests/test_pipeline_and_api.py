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
