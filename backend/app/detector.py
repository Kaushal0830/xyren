"""XGBoost detection engine for the FastAPI backend.

Strictly owns ALL classification decisions. Never calls any LLM.
Uses `ml.inference_utils` so serving logic matches training/evaluation verbatim.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import xgboost as xgb

from backend.app.schemas import DetectionResult, FeatureContribution
from ml.inference_utils import apply_class_thresholds, compute_top_shap_contributions
from ml.schema import CLASS_NAMES


class TrafficDetector:
    """Loaded XGBoost flow classifier with exact TreeSHAP attribution."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        model_path = artifacts_dir / "model.json"
        meta_path = artifacts_dir / "metadata.json"

        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Model artifacts not found in {artifacts_dir}. "
                "Run `python -m ml.train --generate-sample-if-missing` first."
            )

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.feature_names: list[str] = list(self.metadata["feature_names"])
        self.class_names: list[str] = list(self.metadata.get("class_names", CLASS_NAMES))
        self.thresholds: dict[str, float] = {
            str(k): float(v) for k, v in self.metadata.get("thresholds", {}).items()
        }
        self.model_version: str = str(self.metadata.get("model_version", "xgb-cicids2017"))
        self.dataset_kind: str = str(self.metadata.get("dataset_kind", "unknown"))

        self.booster = xgb.Booster()
        self.booster.load_model(str(model_path))

        # Load optional evaluation & FP diagnostic JSONs for /api/metrics
        metrics_path = artifacts_dir / "metrics.json"
        fp_path = artifacts_dir / "false_positive_analysis.json"
        self.metrics_data: dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        )
        self.fp_analysis_data: dict[str, Any] = (
            json.loads(fp_path.read_text(encoding="utf-8")) if fp_path.exists() else {}
        )

    def _vectorize(self, features: dict[str, float]) -> np.ndarray:
        """Convert feature dict to ordered float32 vector, guarding against NaN/Inf."""
        vec = np.zeros(len(self.feature_names), dtype=np.float32)
        for i, fname in enumerate(self.feature_names):
            raw_val = features.get(fname, 0.0)
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                val = 0.0
            if not math.isfinite(val):
                val = 0.0
            vec[i] = val
        return vec

    def predict_one(
        self,
        features: dict[str, float],
        *,
        include_shap: bool = True,
    ) -> DetectionResult:
        """Score a single flow and optionally compute top-5 TreeSHAP drivers."""
        t0 = time.perf_counter()
        vec = self._vectorize(features)
        dmat = xgb.DMatrix(vec.reshape(1, -1), feature_names=self.feature_names)
        probs = self.booster.predict(dmat)[0]
        pred_idx = int(apply_class_thresholds(probs, self.thresholds))
        pred_class = self.class_names[pred_idx]
        is_attack = pred_class != "BENIGN"

        contributions: list[FeatureContribution] = []
        if include_shap:
            raw_drivers = compute_top_shap_contributions(
                self.booster,
                vec,
                self.feature_names,
                predicted_class_idx=pred_idx,
                top_k=5,
            )
            contributions = [FeatureContribution(**d) for d in raw_drivers]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return DetectionResult(
            model_version=self.model_version,
            predicted_class=pred_class,  # type: ignore[arg-type]
            is_attack=is_attack,
            confidence=round(float(probs[pred_idx]), 4),
            probabilities={
                cls: round(float(probs[i]), 4) for i, cls in enumerate(self.class_names)
            },
            applied_threshold=self.thresholds.get(pred_class) if is_attack else None,
            top_feature_contributions=contributions,
            inference_latency_ms=latency_ms,
        )

    def predict_batch(
        self,
        feature_dicts: list[dict[str, float]],
        *,
        shap_on_attacks_only: bool = True,
    ) -> tuple[list[DetectionResult], float]:
        """Vectorized batch prediction with TreeSHAP computed only on alerts by default."""
        if not feature_dicts:
            return [], 0.0

        t0 = time.perf_counter()
        matrix = np.vstack([self._vectorize(f) for f in feature_dicts])
        dmat = xgb.DMatrix(matrix, feature_names=self.feature_names)
        probs_batch = self.booster.predict(dmat)
        preds = apply_class_thresholds(probs_batch, self.thresholds)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_flow_base_ms = batch_ms / max(1, len(feature_dicts))

        results: list[DetectionResult] = []
        for i, pred_idx_raw in enumerate(preds):
            pred_idx = int(pred_idx_raw)
            pred_class = self.class_names[pred_idx]
            is_attack = pred_class != "BENIGN"
            probs = probs_batch[i]

            contributions: list[FeatureContribution] = []
            extra_ms = 0.0
            if (not shap_on_attacks_only) or is_attack:
                ts0 = time.perf_counter()
                raw_drivers = compute_top_shap_contributions(
                    self.booster,
                    matrix[i],
                    self.feature_names,
                    predicted_class_idx=pred_idx,
                    top_k=5,
                )
                contributions = [FeatureContribution(**d) for d in raw_drivers]
                extra_ms = (time.perf_counter() - ts0) * 1000.0

            results.append(
                DetectionResult(
                    model_version=self.model_version,
                    predicted_class=pred_class,  # type: ignore[arg-type]
                    is_attack=is_attack,
                    confidence=round(float(probs[pred_idx]), 4),
                    probabilities={
                        cls: round(float(probs[j]), 4)
                        for j, cls in enumerate(self.class_names)
                    },
                    applied_threshold=self.thresholds.get(pred_class) if is_attack else None,
                    top_feature_contributions=contributions,
                    inference_latency_ms=round(per_flow_base_ms + extra_ms, 3),
                )
            )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return results, total_ms
