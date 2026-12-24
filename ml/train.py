"""Train, tune, evaluate, and export the XGBoost CICIDS2017 anomaly detector.

Produces:
- artifacts/model.json                  (XGBoost JSON booster — portable & safe)
- artifacts/metadata.json               (schema, tuned thresholds, cleaning report)
- artifacts/metrics.json                (baseline vs balanced+tuned P/R/F1, PR-AUC, CM)
- artifacts/false_positive_analysis.json (per-class FP drivers, causes, operational costs)
- artifacts/replay_flows.jsonl          (chronological held-out test flows for dashboard)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import xgboost as xgb

from ml.data_loader import DatasetBundle, load_and_clean_cicids
from ml.generate_sample_data import generate_cicids_sample_csv
from ml.inference_utils import apply_class_thresholds
from ml.schema import CLASS_NAMES, CLASS_TO_IDX, FEATURE_DESCRIPTIONS


FP_DOMAIN_KNOWLEDGE: dict[str, dict[str, Any]] = {
    "DDoS": {
        "likely_benign_causes": [
            "Bursty CDN asset fetches, software updates, or large backup transfers producing high packet rates and short inter-arrival times.",
            "Unidirectional telemetry streams (metrics/logging shippers) or webhook fan-outs with asymmetric forward-to-backward packet ratios.",
            "Clients experiencing asymmetric routing or upstream packet loss, resulting in many forward retransmissions with few backward ACKs.",
        ],
        "operational_cost": (
            "HIGH: Automated DDoS mitigations (rate-limiting, WAF challenges, or BGP blackholing) "
            "triggered by false positives can cause self-inflicted outages for legitimate high-volume "
            "customers, APIs, or CDN egress nodes, while paging on-call SRE/NetOps teams."
        ),
        "mitigation_strategies": [
            "Require host- or subnet-level volumetric correlation (e.g., sustained rate across >= N flows in a 10s window) before triggering automated mitigation.",
            "Raise the DDoS decision threshold on high-throughput egress paths or maintain a downstream allowlist for known CDN/backup peers.",
            "Pair flow features with SYN-to-ACK completion ratio aggregated per destination VIP.",
        ],
    },
    "PortScan": {
        "likely_benign_causes": [
            "Load-balancer, Kubernetes liveness/readiness, or Nagios/Prometheus TCP health checks that open brief connections and tear them down with RST/FIN and zero payload.",
            "Internal vulnerability scanners, asset discovery tools, or service-mesh sidecars probing peer ports.",
            "Clients attempting to reach a recently restarted or closed microservice port (immediate SYN -> RST exchange).",
        ],
        "operational_cost": (
            "MEDIUM: High alert volume causing SOC analyst fatigue and wasted triage cycles; "
            "if tied to automated NAC/firewall quarantine, can accidentally isolate infrastructure "
            "monitoring servers or NAT gateways serving hundreds of office users."
        ),
        "mitigation_strategies": [
            "Correlate single-flow PortScan alerts with distinct destination port fan-out per source IP over a 30-60s sliding window (a single closed-port RST is rarely a scan; 30 distinct ports is).",
            "Maintain a CMDB-synced allowlist of authorized health-checkers and vulnerability scanners in the SOAR/triage layer (never hardcode IPs into the ML model).",
        ],
    },
    "BruteForce": {
        "likely_benign_causes": [
            "Misconfigured CI/CD runners, cron jobs, or SSH/SFTP sync scripts retrying with an expired key or rotated credential.",
            "Automated monitoring or service accounts opening repeated short bidirectional TLS/SSH/API sessions with uniform packet sizes and regular intervals.",
            "Interactive admin sessions over SSH with scripted command bursts resembling Patator auth loops.",
        ],
        "operational_cost": (
            "MEDIUM-HIGH: Automated account lockouts or IP bans can break production deployment "
            "pipelines, batch ETL jobs, or remote admin access; manual triage requires correlating "
            "flow alerts against identity/PAM/sshd auth logs (5-15 minutes per ticket)."
        ),
        "mitigation_strategies": [
            "Join flow-level BruteForce alerts with application auth logs (failed login counts / PAM events) or require repeated bursts from the same source within a 2-minute window.",
            "Tune the BruteForce probability threshold higher for internal RFC1918 CI/CD subnets while keeping higher sensitivity on internet-facing bastions.",
        ],
    },
}


def compute_damped_class_weights(y: np.ndarray, power: float = 0.75) -> tuple[np.ndarray, dict[str, float]]:
    """Compute inverse-frequency sample weights dampened by `power` in [0, 1].

    power=0.0 -> uniform weights (no rebalancing)
    power=1.0 -> full inverse-frequency balancing (can over-amplify rare classes and spike FPR)
    power=0.75 -> strong recall boost on minority attack classes without extreme FP blowup
    """
    n_samples = len(y)
    n_classes = len(CLASS_NAMES)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    raw_weights = n_samples / (n_classes * np.maximum(counts, 1.0))
    damped = np.power(raw_weights, power)
    # Normalize so mean sample weight is 1.0 (keeps XGBoost min_child_weight scale consistent)
    sample_weights = damped[y]
    sample_weights = sample_weights / np.mean(sample_weights)

    class_weight_map = {
        CLASS_NAMES[i]: round(float(damped[i] / np.mean(damped[y])), 4) for i in range(n_classes)
    }
    return sample_weights, class_weight_map


def tune_attack_thresholds_on_val(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    max_benign_fpr: float = 0.025,
) -> dict[str, float]:
    """Coordinate-ascent threshold tuning on the validation split ONLY.

    Optimizes Macro-F1 across all 4 classes while enforcing a realistic SOC
    benign false-positive rate ceiling (`max_benign_fpr`).
    """
    thresholds: dict[str, float] = {cls: 0.50 for cls in CLASS_NAMES if cls != "BENIGN"}
    grid = np.round(np.linspace(0.20, 0.88, 35), 3)

    def _objective(cand_thresholds: dict[str, float]) -> float:
        preds = apply_class_thresholds(val_probs, cand_thresholds)
        macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        benign_mask = y_val == CLASS_TO_IDX["BENIGN"]
        fpr = float(np.mean(preds[benign_mask] != CLASS_TO_IDX["BENIGN"])) if np.any(benign_mask) else 0.0
        # Soft penalty if benign FPR exceeds operational budget
        penalty = max(0.0, fpr - max_benign_fpr) * 2.5
        return macro_f1 - penalty

    best_score = _objective(thresholds)
    for _pass in range(2):
        for cls in [c for c in CLASS_NAMES if c != "BENIGN"]:
            best_t = thresholds[cls]
            for t in grid:
                trial = dict(thresholds)
                trial[cls] = float(t)
                score = _objective(trial)
                if score > best_score + 1e-6:
                    best_score = score
                    best_t = float(t)
            thresholds[cls] = best_t

    return {k: round(v, 3) for k, v in thresholds.items()}


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Compute rich imbalanced-aware evaluation metrics and confusion matrix."""
    labels = list(range(len(CLASS_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    y_bin = label_binarize(y_true, classes=labels)
    per_class: dict[str, dict[str, Any]] = {}
    pr_aucs: list[float] = []
    roc_aucs: list[float] = []

    for idx, cls_name in enumerate(CLASS_NAMES):
        has_pos = int(support[idx]) > 0
        has_neg = int(support[idx]) < len(y_true)
        pr_auc = float(average_precision_score(y_bin[:, idx], probs[:, idx])) if has_pos else 0.0
        roc_auc = float(roc_auc_score(y_bin[:, idx], probs[:, idx])) if (has_pos and has_neg) else 0.0
        pr_aucs.append(pr_auc)
        roc_aucs.append(roc_auc)
        per_class[cls_name] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "support": int(support[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = np.divide(
        cm.astype(np.float64),
        np.maximum(cm.sum(axis=1, keepdims=True), 1),
    )

    benign_idx = CLASS_TO_IDX["BENIGN"]
    benign_mask = y_true == benign_idx
    benign_fp_count = int(np.sum(y_pred[benign_mask] != benign_idx))
    benign_fpr = float(benign_fp_count / max(1, int(np.sum(benign_mask))))

    attack_mask = ~benign_mask
    attack_detected = int(np.sum(y_pred[attack_mask] != benign_idx))
    binary_attack_recall = float(attack_detected / max(1, int(np.sum(attack_mask))))

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "macro_pr_auc": round(float(np.mean(pr_aucs)), 4),
        "macro_roc_auc": round(float(np.mean(roc_aucs)), 4),
        "benign_false_positive_count": benign_fp_count,
        "benign_false_positive_rate": round(benign_fpr, 4),
        "binary_attack_detection_rate": round(binary_attack_recall, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "counts": cm.tolist(),
            "normalized": [[round(float(x), 4) for x in row] for row in cm_norm],
        },
    }


def analyze_false_positives(
    booster: xgb.Booster,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    """Programmatically dissect every Benign flow misclassified as an attack."""
    benign_idx = CLASS_TO_IDX["BENIGN"]
    benign_total = int(np.sum(y_test == benign_idx))
    fp_mask_all = (y_test == benign_idx) & (y_pred != benign_idx)
    total_fps = int(np.sum(fp_mask_all))

    true_benign_df = X_test.loc[(y_test == benign_idx) & (y_pred == benign_idx)]

    by_predicted_attack: dict[str, Any] = {}
    for cls_name in [c for c in CLASS_NAMES if c != "BENIGN"]:
        cls_idx = CLASS_TO_IDX[cls_name]
        cls_fp_mask = (y_test == benign_idx) & (y_pred == cls_idx)
        cls_fp_indices = np.where(cls_fp_mask)[0]
        count = int(len(cls_fp_indices))
        domain = FP_DOMAIN_KNOWLEDGE[cls_name]

        top_drivers: list[dict[str, Any]] = []
        sample_cases: list[dict[str, Any]] = []

        if count > 0:
            fp_df = X_test.iloc[cls_fp_indices]
            true_atk_df = X_test.loc[y_test == cls_idx]

            dmat_fp = xgb.DMatrix(fp_df.to_numpy(dtype=np.float32), feature_names=feature_names)
            contribs = booster.predict(dmat_fp, pred_contribs=True)
            # Positive contributions pushed the prediction toward cls_idx
            cls_contribs = contribs[:, cls_idx, :-1]
            mean_pos_contrib = np.mean(np.maximum(cls_contribs, 0.0), axis=0)
            top_feat_indices = np.argsort(mean_pos_contrib)[::-1][:6]

            for fidx in top_feat_indices:
                fname = feature_names[int(fidx)]
                top_drivers.append(
                    {
                        "feature": fname,
                        "description": FEATURE_DESCRIPTIONS.get(fname, fname),
                        "mean_positive_shap": round(float(mean_pos_contrib[int(fidx)]), 4),
                        "fp_median": round(float(fp_df[fname].median()), 3),
                        "true_benign_median": round(float(true_benign_df[fname].median()), 3)
                        if len(true_benign_df) > 0
                        else 0.0,
                        "true_attack_median": round(float(true_atk_df[fname].median()), 3)
                        if len(true_atk_df) > 0
                        else 0.0,
                    }
                )

            # Save up to 3 highest-confidence FPs as concrete diagnostic cases
            fp_confidences = probs[cls_fp_indices, cls_idx]
            top_case_order = np.argsort(fp_confidences)[::-1][:3]
            for pos in top_case_order:
                row_idx = int(cls_fp_indices[int(pos)])
                row_shap = cls_contribs[int(pos)]
                f_top = np.argsort(row_shap)[::-1][:4]
                sample_cases.append(
                    {
                        "test_row_index": row_idx,
                        "predicted_attack": cls_name,
                        "predicted_probability": round(float(probs[row_idx, cls_idx]), 4),
                        "benign_probability": round(float(probs[row_idx, benign_idx]), 4),
                        "key_features": {
                            feature_names[int(fi)]: round(float(X_test.iloc[row_idx, int(fi)]), 3)
                            for fi in f_top
                        },
                    }
                )

        by_predicted_attack[cls_name] = {
            "false_positive_count": count,
            "class_fpr_over_benign": round(float(count / max(1, benign_total)), 5),
            "share_of_all_fps": round(float(count / max(1, total_fps)), 4),
            "top_driving_features": top_drivers,
            "likely_benign_causes": domain["likely_benign_causes"],
            "operational_cost": domain["operational_cost"],
            "mitigation_strategies": domain["mitigation_strategies"],
            "example_cases": sample_cases,
        }

    return {
        "summary": {
            "total_benign_test_flows": benign_total,
            "total_false_positives": total_fps,
            "overall_benign_fpr": round(float(total_fps / max(1, benign_total)), 4),
            "note": (
                "False positives are BENIGN test flows predicted as an attack class. "
                "Feature medians compare misclassified benign flows against true benign "
                "and true attack distributions to expose the exact overlap driving errors."
            ),
        },
        "by_predicted_attack": by_predicted_attack,
    }


def export_replay_stream(
    bundle: DatasetBundle,
    output_path: Path,
    max_flows: int = 600,
    seed: int = 42,
) -> int:
    """Export held-out test flows ordered chronologically for the live React replay.

    Using ONLY held-out test flows ensures the dashboard demonstrates real
    out-of-sample generalization (including genuine alerts and occasional FPs).
    """
    X_test = bundle.X_test
    y_test = bundle.y_test
    meta_test = bundle.meta_test

    n_test = len(X_test)
    if n_test <= max_flows:
        selected = np.arange(n_test)
    else:
        # Stratified downsample to max_flows while preserving rare attack bursts
        rng = np.random.default_rng(seed)
        selected_parts: list[np.ndarray] = []
        # Aim for ~72% benign and ~28% attacks in replay so the demo shows rich activity
        # while clearly reflecting benign dominance
        target_counts = {
            CLASS_TO_IDX["BENIGN"]: int(max_flows * 0.72),
            CLASS_TO_IDX["DDoS"]: int(max_flows * 0.11),
            CLASS_TO_IDX["PortScan"]: int(max_flows * 0.10),
            CLASS_TO_IDX["BruteForce"]: int(max_flows * 0.07),
        }
        for cls_idx, target_n in target_counts.items():
            cls_pos = np.where(y_test == cls_idx)[0]
            take = min(len(cls_pos), target_n)
            if take > 0:
                chosen = rng.choice(cls_pos, size=take, replace=False)
                selected_parts.append(chosen)
        selected = np.concatenate(selected_parts)

    # Sort selected test flows chronologically when Timestamp exists
    if "Timestamp" in meta_test.columns:
        ts_parsed = pd.to_datetime(meta_test.iloc[selected]["Timestamp"], dayfirst=True, errors="coerce", format="mixed")
        if ts_parsed.notna().any():
            order = np.argsort(ts_parsed.fillna(pd.Timestamp("2017-07-07")).values, kind="mergesort")
            selected = selected[order]
    else:
        rng = np.random.default_rng(seed)
        rng.shuffle(selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for seq_id, idx in enumerate(selected, start=1):
            meta_row = meta_test.iloc[int(idx)]
            feat_row = X_test.iloc[int(idx)]

            def _get_meta(candidates: tuple[str, ...], default: str) -> str:
                for col in candidates:
                    if col in meta_row.index and pd.notna(meta_row[col]):
                        return str(meta_row[col])
                return default

            context = {
                "flow_id": _get_meta(("Flow ID",), f"FLOW-{seq_id:05d}"),
                "timestamp": _get_meta(("Timestamp",), f"2017-07-07 14:{seq_id // 60:02d}:{seq_id % 60:02d}"),
                "src_ip": _get_meta(("Source IP", "Src IP"), "redacted"),
                "dst_ip": _get_meta(("Destination IP", "Dst IP"), "redacted"),
                "src_port": _get_meta(("Source Port", "Src Port"), "n/a"),
                "dst_port": _get_meta(("Destination Port", "Dst Port"), "n/a"),
                "source_file": _get_meta(("__source_file",), "cicids2017"),
            }
            record = {
                "seq_id": seq_id,
                "context": context,
                "ground_truth": CLASS_NAMES[int(y_test[int(idx)])],
                "raw_label": _get_meta(("__raw_label",), CLASS_NAMES[int(y_test[int(idx)])]),
                "features": {col: round(float(feat_row[col]), 4) for col in bundle.feature_names},
            }
            fh.write(json.dumps(record) + "\n")

    return len(selected)


def train_pipeline(
    data_path: Path,
    artifacts_dir: Path,
    *,
    split_strategy: str = "auto",
    weight_power: float = 0.75,
    max_benign_fpr: float = 0.025,
    max_rows_per_file: int | None = None,
    generate_sample_if_missing: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the end-to-end CICIDS2017 cleaning, training, tuning, and analysis pipeline."""
    if generate_sample_if_missing:
        csvs = list(data_path.glob("*.csv")) if data_path.is_dir() else ([data_path] if data_path.exists() else [])
        if not csvs:
            sample_target = data_path / "cicids2017_sample.csv" if data_path.is_dir() else data_path
            print(f"[data] No CSVs found in {data_path}; generating realistic CICIDS2017-schema sample...")
            generate_cicids_sample_csv(sample_target, n_samples=24_000, seed=seed)

    print(f"[data] Loading & cleaning CICIDS2017 CSVs from {data_path}...")
    bundle = load_and_clean_cicids(
        data_path,
        split_strategy=split_strategy,
        max_rows_per_file=max_rows_per_file,
        random_state=seed,
    )
    report = bundle.cleaning_report
    print(
        f"[data] Raw rows: {report['raw_rows']:,} -> Clean unique rows: {report['clean_unique_rows']:,} "
        f"(dropped {report['dropped_nan_or_inf_rows']:,} Inf/NaN, "
        f"{report['dropped_negative_duration_or_rate_rows']:,} neg-duration, "
        f"{report['dropped_exact_duplicate_rows']:,} duplicates)"
    )
    print(
        f"[data] Features: {report['final_feature_count']} behavioral columns "
        f"(dropped {len(report['dropped_identifier_columns'])} identifier/leakage cols, "
        f"{len(report['dropped_zero_variance_columns'])} zero-variance cols)"
    )
    print(f"[data] Split strategy: {report['split_strategy']} -> {report['split_sizes']}")

    common_params: dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": len(CLASS_NAMES),
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_estimators": 350,
        "max_depth": 6,
        "learning_rate": 0.06,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
        "early_stopping_rounds": 25,
        "random_state": seed,
        "n_jobs": -1,
    }

    # 1. Baseline model (unweighted + default argmax) for honest ablation
    print("[train] Training unweighted baseline XGBoost (for ablation comparison)...")
    baseline_model = xgb.XGBClassifier(**common_params)
    baseline_model.fit(
        bundle.X_train,
        bundle.y_train,
        eval_set=[(bundle.X_val, bundle.y_val)],
        verbose=False,
    )
    baseline_test_probs = baseline_model.predict_proba(bundle.X_test)
    baseline_test_preds = np.argmax(baseline_test_probs, axis=1)
    baseline_metrics = evaluate_predictions(bundle.y_test, baseline_test_preds, baseline_test_probs)

    # 2. Production model (damped inverse-frequency class weights + val-tuned thresholds)
    print(f"[train] Training balanced XGBoost (damped class weight power={weight_power})...")
    sample_weights, class_weight_map = compute_damped_class_weights(bundle.y_train, power=weight_power)
    model = xgb.XGBClassifier(**common_params)
    model.fit(
        bundle.X_train,
        bundle.y_train,
        sample_weight=sample_weights,
        eval_set=[(bundle.X_val, bundle.y_val)],
        verbose=False,
    )

    val_probs = model.predict_proba(bundle.X_val)
    tuned_thresholds = tune_attack_thresholds_on_val(
        val_probs,
        bundle.y_val,
        max_benign_fpr=max_benign_fpr,
    )
    print(f"[tune] Validation-tuned per-attack thresholds (FPR cap={max_benign_fpr:.1%}): {tuned_thresholds}")

    test_probs = model.predict_proba(bundle.X_test)
    test_preds = apply_class_thresholds(test_probs, tuned_thresholds)
    prod_metrics = evaluate_predictions(bundle.y_test, test_preds, test_probs)

    # Feature importances (gain)
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    sorted_gains = sorted(gain_scores.items(), key=lambda kv: kv[1], reverse=True)[:20]
    total_gain = sum(v for _, v in sorted_gains) or 1.0
    top_features = [
        {
            "feature": fname,
            "gain": round(float(score), 4),
            "normalized_share": round(float(score / total_gain), 4),
            "description": FEATURE_DESCRIPTIONS.get(fname, fname),
        }
        for fname, score in sorted_gains
    ]

    # False positive deep-dive on held-out test set
    print("[analyze] Running TreeSHAP false-positive root-cause analysis on test set...")
    fp_analysis = analyze_false_positives(
        booster,
        bundle.X_test,
        bundle.y_test,
        test_preds,
        test_probs,
        bundle.feature_names,
    )

    # Save artifacts
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "model.json"
    booster.save_model(str(model_path))

    replay_count = export_replay_stream(
        bundle,
        artifacts_dir / "replay_flows.jsonl",
        max_flows=600,
        seed=seed,
    )

    dataset_kind = (
        "cicids2017_schema_sample"
        if report["files_loaded"] == ["cicids2017_sample.csv"]
        else "official_cicids2017_csvs"
    )

    metadata = {
        "model_version": f"xgb-cicids2017-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_kind": dataset_kind,
        "class_names": CLASS_NAMES,
        "feature_names": bundle.feature_names,
        "thresholds": tuned_thresholds,
        "imbalance_handling": {
            "method": "damped_inverse_frequency_sample_weights_plus_val_threshold_tuning",
            "weight_power": weight_power,
            "class_weights": class_weight_map,
            "val_max_benign_fpr_target": max_benign_fpr,
        },
        "best_iteration": int(model.best_iteration) if model.best_iteration is not None else common_params["n_estimators"],
        "cleaning_report": report,
        "replay_flows_exported": replay_count,
    }

    metrics_payload = {
        "dataset_kind": dataset_kind,
        "split_strategy": report["split_strategy"],
        "production_model": prod_metrics,
        "baseline_unweighted_model": baseline_metrics,
        "tuned_thresholds": tuned_thresholds,
        "class_weights": class_weight_map,
        "top_feature_importances": top_features,
        "cleaning_report": report,
    }

    (artifacts_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (artifacts_dir / "false_positive_analysis.json").write_text(
        json.dumps(fp_analysis, indent=2), encoding="utf-8"
    )

    _print_summary(baseline_metrics, prod_metrics, fp_analysis)
    print(f"\n[done] Saved model & diagnostic artifacts to: {artifacts_dir.resolve()}")
    return metrics_payload


def _print_summary(
    baseline: dict[str, Any],
    prod: dict[str, Any],
    fp_analysis: dict[str, Any],
) -> None:
    """Print clean interview-ready CLI tables."""
    print("\n" + "=" * 78)
    print("HELD-OUT TEST SET EVALUATION: BASELINE vs BALANCED + THRESHOLD-TUNED")
    print("=" * 78)
    print(
        f"{'Metric':<30} {'Baseline (Unweighted)':>22} {'Production (Balanced)':>22}"
    )
    print("-" * 78)
    for key, label in (
        ("macro_f1", "Macro F1 (Primary)"),
        ("macro_pr_auc", "Macro PR-AUC"),
        ("weighted_f1", "Weighted F1"),
        ("accuracy", "Accuracy (Misleading!)"),
        ("binary_attack_detection_rate", "Attack Detection Rate"),
        ("benign_false_positive_rate", "Benign False Positive Rate"),
    ):
        print(f"{label:<30} {baseline[key]:>22.4f} {prod[key]:>22.4f}")

    print("\nPER-CLASS PERFORMANCE (PRODUCTION MODEL):")
    print(f"{'Class':<14} {'Precision':>10} {'Recall':>10} {'F1':>10} {'PR-AUC':>10} {'Support':>10}")
    print("-" * 68)
    for cls in CLASS_NAMES:
        row = prod["per_class"][cls]
        print(
            f"{cls:<14} {row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['f1']:>10.4f} {row['pr_auc']:>10.4f} {row['support']:>10d}"
        )

    print("\nCONFUSION MATRIX (rows=True, cols=Predicted):")
    cm = prod["confusion_matrix"]
    corner = "True / Pred"
    header = f"{corner:<14}" + "".join(f"{c:>12}" for c in cm["labels"])
    print(header)
    for cls, row in zip(cm["labels"], cm["counts"]):
        print(f"{cls:<14}" + "".join(f"{val:>12d}" for val in row))

    print("\nFALSE POSITIVE SUMMARY (BENIGN misclassified as Attack):")
    summary = fp_analysis["summary"]
    print(
        f"Total Benign FPs: {summary['total_false_positives']} / "
        f"{summary['total_benign_test_flows']} ({summary['overall_benign_fpr']:.2%})"
    )
    for cls, info in fp_analysis["by_predicted_attack"].items():
        top_feat = info["top_driving_features"][0]["feature"] if info["top_driving_features"] else "n/a"
        print(
            f"  BENIGN -> {cls:<10}: {info['false_positive_count']:>4d} flows "
            f"(FPR {info['class_fpr_over_benign']:.3%}, top driver: {top_feat})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost CICIDS2017 network traffic anomaly detector.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing CICIDS2017 CSV file(s), or a single CSV path.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Output directory for model and evaluation artifacts.",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("auto", "time", "stratified"),
        default="auto",
        help="Split strategy: auto uses within-class chronological split if Timestamp exists.",
    )
    parser.add_argument(
        "--weight-power",
        type=float,
        default=0.75,
        help="Damping exponent for inverse-frequency class weights (0=uniform, 1=full balanced).",
    )
    parser.add_argument(
        "--max-benign-fpr",
        type=float,
        default=0.025,
        help="Operational benign false-positive rate cap used during validation threshold tuning.",
    )
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="Optional cap on rows read per CSV file (useful for fast iteration on full 800MB dataset).",
    )
    parser.add_argument(
        "--generate-sample-if-missing",
        action="store_true",
        help="Generate realistic CICIDS2017-schema sample CSV if data-dir has no CSV files.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    train_pipeline(
        data_path=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        split_strategy=args.split_strategy,
        weight_power=args.weight_power,
        max_benign_fpr=args.max_benign_fpr,
        max_rows_per_file=args.max_rows_per_file,
        generate_sample_if_missing=args.generate_sample_if_missing,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
