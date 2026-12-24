"""CICIDS2017 data ingestion, quirk remediation, leakage prevention, and honest splitting.

Explicitly handles documented CICIDS2017 / CICFlowMeter pitfalls:
1. Encoding quirks (latin-1/cp1252 characters such as en-dash in Web Attack labels).
2. Leading/trailing whitespace in CSV headers (' Destination Port', ' Label').
3. Duplicate header emitted by CICFlowMeter ('Fwd Header Length.1').
4. Infinite ('Infinity', '-Infinity') and NaN values in rate columns ('Flow Bytes/s', 'Flow Packets/s').
5. Negative durations / rates caused by CICFlowMeter timestamp wrap bugs.
6. Identifier / leakage columns (Flow ID, IPs, Ports, Timestamp) separated from features
   so models learn flow behavior rather than memorizing lab topology.
7. Exact duplicate feature rows removed BEFORE train/val/test splitting to prevent leakage.
8. Zero-variance features detected strictly on the training split and removed.
9. Honest evaluation split:
   - Time-aware within-class chronological split when Timestamp is available
     (prevents future-to-past temporal leakage while respecting CICIDS2017's
     per-day attack capture schedule).
   - Stratified split after deduplication when Timestamp is absent
     (e.g., MachineLearningCVE CSVs).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml.schema import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DUPLICATE_CICFLOWMETER_COLUMNS,
    IDENTIFIER_AND_LEAKAGE_COLUMNS,
    normalize_raw_label,
)


@dataclass
class DatasetBundle:
    """Cleaned, leakage-free train/val/test splits plus replay metadata and audit report."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    meta_train: pd.DataFrame
    X_val: pd.DataFrame
    y_val: np.ndarray
    meta_val: pd.DataFrame
    X_test: pd.DataFrame
    y_test: np.ndarray
    meta_test: pd.DataFrame
    feature_names: list[str]
    cleaning_report: dict[str, Any]


def _read_csv_with_fallback(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Read a CICIDS2017 CSV handling utf-8 and latin-1/cp1252 encodings."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(
                path,
                nrows=max_rows,
                low_memory=False,
                encoding=encoding,
            )
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode CSV file with utf-8/latin-1/cp1252: {path}")


def _parse_cicids_timestamps(series: pd.Series) -> pd.Series:
    """Parse CICIDS2017 timestamps (DD/MM/YYYY H:MM[:SS] or ISO formats)."""
    parsed = pd.to_datetime(series, dayfirst=True, errors="coerce", format="mixed")
    if parsed.isna().mean() > 0.5:
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed


def _split_within_class_chronological(
    df_features: pd.DataFrame,
    y: np.ndarray,
    timestamps: pd.Series,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronologically split each class (70/15/15) by timestamp.

    Why within-class chronological instead of naive global chronological?
    In official CICIDS2017, attacks are captured on separate days (e.g., BruteForce
    on Tuesday, DDoS and PortScan on Friday afternoon). A naive global time split
    puts 100% of Friday attacks into the test set and 0% in train. Splitting each
    class chronologically guarantees zero future-to-past temporal leakage within
    every attack campaign while keeping all classes represented in train/val/test.
    """
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for cls_idx in range(len(CLASS_NAMES)):
        cls_positions = np.where(y == cls_idx)[0]
        if len(cls_positions) == 0:
            continue
        cls_ts = timestamps.iloc[cls_positions]
        order = np.argsort(cls_ts.values, kind="mergesort")
        ordered_pos = cls_positions[order]

        n = len(ordered_pos)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        train_idx.extend(ordered_pos[:n_train].tolist())
        val_idx.extend(ordered_pos[n_train : n_train + n_val].tolist())
        test_idx.extend(ordered_pos[n_train + n_val :].tolist())

    return np.array(train_idx, dtype=int), np.array(val_idx, dtype=int), np.array(test_idx, dtype=int)


def load_and_clean_cicids(
    data_path: Path,
    *,
    split_strategy: str = "auto",
    max_rows_per_file: int | None = None,
    random_state: int = 42,
) -> DatasetBundle:
    """Load CICIDS2017 CSV(s), clean known quirks, prevent leakage, and split honestly."""
    if data_path.is_file():
        csv_files = [data_path]
    elif data_path.is_dir():
        csv_files = sorted(data_path.glob("*.csv"))
    else:
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_path}. Place official CICIDS2017 CSVs in data/raw/ "
            "or run `python -m ml.generate_sample_data`."
        )

    frames: list[pd.DataFrame] = []
    files_loaded: list[str] = []
    for csv_file in csv_files:
        df_part = _read_csv_with_fallback(csv_file, max_rows=max_rows_per_file)
        # 1. Strip whitespace from column names (classic CICIDS2017 quirk)
        df_part.columns = [str(c).strip() for c in df_part.columns]
        # Remove duplicate column names if pandas didn't suffix them
        df_part = df_part.loc[:, ~df_part.columns.duplicated()]
        df_part["__source_file"] = csv_file.name
        frames.append(df_part)
        files_loaded.append(csv_file.name)

    raw_df = pd.concat(frames, ignore_index=True)
    raw_row_count = len(raw_df)

    # Identify label column
    label_col = None
    for candidate in ("Label", "label", "Attack", "Class"):
        if candidate in raw_df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError(f"Could not find 'Label' column in CSV headers: {list(raw_df.columns[:10])}")

    # 2. Drop duplicate CICFlowMeter column ('Fwd Header Length.1')
    dropped_duplicate_cols = [c for c in DUPLICATE_CICFLOWMETER_COLUMNS if c in raw_df.columns]
    if dropped_duplicate_cols:
        raw_df = raw_df.drop(columns=dropped_duplicate_cols)

    # 3. Normalize labels to canonical 4-class taxonomy
    raw_df["__raw_label"] = raw_df[label_col].astype(str).str.strip()
    raw_df["__canonical_label"] = raw_df["__raw_label"].map(normalize_raw_label)
    unknown_mask = raw_df["__canonical_label"].isna()
    unknown_label_counts = raw_df.loc[unknown_mask, "__raw_label"].value_counts().to_dict()
    dropped_unknown_labels = int(unknown_mask.sum())
    df = raw_df.loc[~unknown_mask].copy()

    # 4. Separate identifier / leakage columns for replay context & time splitting ONLY
    meta_cols_present = [
        c
        for c in (
            "Flow ID",
            "Source IP",
            "Src IP",
            "Destination IP",
            "Dst IP",
            "Source Port",
            "Src Port",
            "Destination Port",
            "Dst Port",
            "Timestamp",
            "Protocol",
        )
        if c in df.columns
    ]
    dropped_identifier_cols = [c for c in df.columns if c in IDENTIFIER_AND_LEAKAGE_COLUMNS]

    meta_df = df[meta_cols_present + ["__raw_label", "__canonical_label", "__source_file"]].copy()

    # Candidate numeric behavioral feature columns (strictly excluding identifiers & label)
    exclude_cols = (
        IDENTIFIER_AND_LEAKAGE_COLUMNS
        | DUPLICATE_CICFLOWMETER_COLUMNS
        | {label_col, "__raw_label", "__canonical_label", "__source_file"}
    )
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Coerce features to numeric, turning malformed strings ('Infinity', 'NaN', etc.) into NaN/Inf
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    # 5. Explicitly detect & remove Inf and NaN rows
    inf_mask = np.isinf(X.to_numpy(dtype=np.float64, copy=False)).any(axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    nan_or_inf_mask = X.isna().any(axis=1)
    n_inf_rows = int(inf_mask.sum())
    n_nan_or_inf_rows = int(nan_or_inf_mask.sum())

    keep_valid = ~nan_or_inf_mask
    X = X.loc[keep_valid].reset_index(drop=True)
    meta_df = meta_df.loc[keep_valid].reset_index(drop=True)

    # 6. Explicitly filter negative Flow Duration / impossible negative rate bugs
    neg_mask = pd.Series(False, index=X.index)
    for col in ("Flow Duration", "Flow Bytes/s", "Flow Packets/s"):
        if col in X.columns:
            neg_mask = neg_mask | (X[col] < 0)
    n_negative_bug_rows = int(neg_mask.sum())
    if n_negative_bug_rows > 0:
        X = X.loc[~neg_mask].reset_index(drop=True)
        meta_df = meta_df.loc[~neg_mask].reset_index(drop=True)

    # 7. Deduplicate exact behavioral feature rows BEFORE splitting to eliminate leakage
    dup_mask = X.duplicated(keep="first")
    n_duplicate_rows = int(dup_mask.sum())
    dup_by_class = meta_df.loc[dup_mask, "__canonical_label"].value_counts().to_dict()
    if n_duplicate_rows > 0:
        X = X.loc[~dup_mask].reset_index(drop=True)
        meta_df = meta_df.loc[~dup_mask].reset_index(drop=True)

    # Encode labels
    y = meta_df["__canonical_label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    # 8. Decide split strategy: time-aware chronological vs stratified
    has_valid_timestamps = False
    parsed_ts = pd.Series(pd.NaT, index=meta_df.index)
    if "Timestamp" in meta_df.columns:
        parsed_ts = _parse_cicids_timestamps(meta_df["Timestamp"])
        if parsed_ts.notna().mean() > 0.95 and parsed_ts.nunique() > 10:
            has_valid_timestamps = True

    if split_strategy == "time" and not has_valid_timestamps:
        raise ValueError("Requested split_strategy='time' but no valid Timestamp column was found.")

    use_time_split = (split_strategy == "time") or (split_strategy == "auto" and has_valid_timestamps)

    if use_time_split:
        train_idx, val_idx, test_idx = _split_within_class_chronological(X, y, parsed_ts)
        actual_split_strategy = "within_class_chronological_70_15_15"
    else:
        all_idx = np.arange(len(X))
        train_idx, temp_idx = train_test_split(
            all_idx,
            test_size=0.30,
            stratify=y,
            random_state=random_state,
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=0.50,
            stratify=y[temp_idx],
            random_state=random_state,
        )
        actual_split_strategy = "stratified_post_dedup_70_15_15"

    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y[train_idx]
    meta_train = meta_df.iloc[train_idx].reset_index(drop=True)

    X_val = X.iloc[val_idx].reset_index(drop=True)
    y_val = y[val_idx]
    meta_val = meta_df.iloc[val_idx].reset_index(drop=True)

    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y[test_idx]
    meta_test = meta_df.iloc[test_idx].reset_index(drop=True)

    # 9. Drop zero-variance / constant columns detected ONLY on X_train (no test leakage)
    train_nunique = X_train.nunique(dropna=True)
    constant_cols = train_nunique[train_nunique <= 1].index.tolist()
    if constant_cols:
        X_train = X_train.drop(columns=constant_cols)
        X_val = X_val.drop(columns=constant_cols)
        X_test = X_test.drop(columns=constant_cols)

    # Cast to float32 for fast XGBoost memory layout
    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)
    X_test = X_test.astype(np.float32)

    final_features = list(X_train.columns)

    def _count_dict(arr: np.ndarray) -> dict[str, int]:
        return {name: int((arr == idx).sum()) for idx, name in enumerate(CLASS_NAMES)}

    cleaning_report: dict[str, Any] = {
        "files_loaded": files_loaded,
        "raw_rows": int(raw_row_count),
        "dropped_unknown_label_rows": dropped_unknown_labels,
        "unknown_label_breakdown": {str(k): int(v) for k, v in unknown_label_counts.items()},
        "rows_with_infinite_values": n_inf_rows,
        "dropped_nan_or_inf_rows": n_nan_or_inf_rows,
        "dropped_negative_duration_or_rate_rows": n_negative_bug_rows,
        "dropped_exact_duplicate_rows": n_duplicate_rows,
        "duplicate_rows_by_class": {str(k): int(v) for k, v in dup_by_class.items()},
        "clean_unique_rows": int(len(X)),
        "dropped_identifier_columns": sorted(dropped_identifier_cols),
        "dropped_duplicate_columns": sorted(dropped_duplicate_cols),
        "dropped_zero_variance_columns": sorted(constant_cols),
        "final_feature_count": len(final_features),
        "split_strategy": actual_split_strategy,
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "class_distribution": {
            "train": _count_dict(y_train),
            "val": _count_dict(y_val),
            "test": _count_dict(y_test),
        },
    }

    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        meta_train=meta_train,
        X_val=X_val,
        y_val=y_val,
        meta_val=meta_val,
        X_test=X_test,
        y_test=y_test,
        meta_test=meta_test,
        feature_names=final_features,
        cleaning_report=cleaning_report,
    )
