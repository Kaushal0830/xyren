"""Shared inference helpers to guarantee zero train/serve skew.

Both `ml/train.py` and `backend/app/detector.py` import these exact functions for:
- Applying per-attack-class decision thresholds to XGBoost softmax probabilities
- Extracting per-prediction TreeSHAP feature contributions directly from XGBoost
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xgboost as xgb

from ml.schema import CLASS_NAMES, CLASS_TO_IDX, FEATURE_DESCRIPTIONS


def apply_class_thresholds(
    probs: np.ndarray,
    thresholds: dict[str, float],
) -> np.ndarray:
    """Apply per-attack-class thresholds to multi-class probabilities.

    Rule:
    - BENIGN is index 0; attack classes are indices 1..K-1.
    - For each attack class c, compute relative exceedance = p[c] / threshold[c]
      whenever p[c] >= threshold[c].
    - If one or more attack classes clear their threshold, predict the class with
      the largest relative exceedance. Otherwise predict BENIGN (0).

    This gives SOC teams independent precision/recall control per attack type
    without retraining the underlying model.
    """
    probs = np.asarray(probs, dtype=np.float64)
    single = probs.ndim == 1
    if single:
        probs = probs[np.newaxis, :]

    n_samples = probs.shape[0]
    preds = np.zeros(n_samples, dtype=np.int64)

    attack_indices = [CLASS_TO_IDX[c] for c in CLASS_NAMES if c != "BENIGN"]
    thresh_vec = np.array(
        [max(1e-6, float(thresholds.get(CLASS_NAMES[idx], 0.5))) for idx in attack_indices],
        dtype=np.float64,
    )

    attack_probs = probs[:, attack_indices]
    exceeds = attack_probs >= thresh_vec[np.newaxis, :]
    ratios = np.where(exceeds, attack_probs / thresh_vec[np.newaxis, :], -1.0)

    best_pos = np.argmax(ratios, axis=1)
    best_ratio = ratios[np.arange(n_samples), best_pos]
    has_alert = best_ratio >= 1.0

    for i in np.where(has_alert)[0]:
        preds[i] = attack_indices[int(best_pos[i])]

    return preds[0] if single else preds


def compute_top_shap_contributions(
    booster: xgb.Booster,
    feature_row: np.ndarray,
    feature_names: list[str],
    predicted_class_idx: int,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Compute exact per-flow TreeSHAP contributions for the predicted class.

    Uses XGBoost's native `pred_contribs=True`, which computes exact TreeSHAP
    values in sub-millisecond time without external dependencies.
    """
    row_2d = np.asarray(feature_row, dtype=np.float32).reshape(1, -1)
    dmat = xgb.DMatrix(row_2d, feature_names=feature_names)
    # Shape for multi:softprob is (1, num_classes, num_features + 1)
    contribs = booster.predict(dmat, pred_contribs=True)

    if contribs.ndim == 3:
        class_contribs = contribs[0, predicted_class_idx, :-1]
    elif contribs.ndim == 2:
        class_contribs = contribs[0, :-1]
    else:
        class_contribs = np.zeros(len(feature_names), dtype=np.float32)

    order = np.argsort(np.abs(class_contribs))[::-1][:top_k]
    drivers: list[dict[str, Any]] = []
    for idx in order:
        fname = feature_names[int(idx)]
        shap_val = float(class_contribs[int(idx)])
        feat_val = float(row_2d[0, int(idx)])
        drivers.append(
            {
                "feature": fname,
                "value": round(feat_val, 4),
                "shap_contribution": round(shap_val, 4),
                "direction": "increases_risk" if shap_val >= 0 else "decreases_risk",
                "description": FEATURE_DESCRIPTIONS.get(fname, fname),
            }
        )
    return drivers
