"""Multi-stream CICIDS2017 replay store and live raw CSV ingestion engine.

Provides:
- 5 built-in traffic scenarios drawn strictly from unseen held-out test flows:
  1. `heldout_mixed`       — Chronological held-out test stream
  2. `ddos_wave`           — Baseline traffic hit by a volumetric DDoS / SYN flood wave
  3. `portscan_sweep`      — Baseline traffic interrupted by rapid Nmap-style port scans
  4. `bruteforce_campaign` — Corporate baseline + sustained SSH/FTP brute-force waves
  5. `randomized_live`     — Dynamically reshuffled unseen stream (fresh seed on demand)
- Live raw CICIDS2017 CSV ingestion (`ingest_raw_csv`) that applies the exact same
  quirk remediation (whitespace headers, duplicate `Fwd Header Length.1`, `Inf`/`NaN`,
  negative duration bugs, exact deduplication, and identifier stripping) in memory and
  exposes the uploaded dataset immediately as stream `uploaded_csv`.
"""

from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd

from backend.app.detector import TrafficDetector
from backend.app.schemas import (
    CsvIngestResponse,
    FlowContext,
    ReplayBatchResponse,
    ReplayFlowItem,
    StreamSummary,
)
from ml.schema import (
    DUPLICATE_CICFLOWMETER_COLUMNS,
    IDENTIFIER_AND_LEAKAGE_COLUMNS,
    normalize_raw_label,
)


def _interleave_attack_scenario(
    benign: list[dict[str, Any]],
    attacks: list[dict[str, Any]],
    *,
    lead_in: int = 28,
    tail_out: int = 24,
    burst_benign_ratio: int = 1,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a realistic incident stream: calm baseline -> concentrated attack wave -> recovery."""
    rng = random.Random(seed)
    b_pool = list(benign)
    a_pool = list(attacks)
    rng.shuffle(b_pool)
    rng.shuffle(a_pool)

    stream: list[dict[str, Any]] = []
    # Phase 1: calm baseline
    stream.extend(b_pool[:lead_in])
    remaining_b = b_pool[lead_in:]

    # Phase 2: concentrated attack wave interleaved with background benign traffic
    b_cursor = 0
    for idx, atk in enumerate(a_pool):
        stream.append(atk)
        if burst_benign_ratio > 0 and idx % 2 == 1 and b_cursor < len(remaining_b):
            take = min(burst_benign_ratio, len(remaining_b) - b_cursor)
            stream.extend(remaining_b[b_cursor : b_cursor + take])
            b_cursor += take

    # Phase 3: recovery tail
    if b_cursor < len(remaining_b):
        stream.extend(remaining_b[b_cursor : b_cursor + tail_out])

    return _reindex_records(stream)


def _reindex_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign clean sequential seq_ids without mutating source records."""
    reindexed: list[dict[str, Any]] = []
    for seq_id, rec in enumerate(records, start=1):
        reindexed.append({**rec, "seq_id": seq_id})
    return reindexed


class ReplayStore:
    """Manages built-in CICIDS2017 scenario streams and dynamically uploaded raw CSV streams."""

    def __init__(self, replay_file: Path) -> None:
        self.replay_file = replay_file
        self.base_records: list[dict[str, Any]] = []
        if replay_file.exists():
            with replay_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        self.base_records.append(json.loads(line))

        self._streams: dict[str, list[dict[str, Any]]] = {}
        self._stream_meta: dict[str, tuple[str, str, bool]] = {}
        self._shuffle_counter: int = 1
        self._uploaded_filename: str = ""
        self._build_builtin_streams()

    def _build_builtin_streams(self) -> None:
        benign = [r for r in self.base_records if r.get("ground_truth") == "BENIGN"]
        ddos = [r for r in self.base_records if r.get("ground_truth") == "DDoS"]
        portscan = [r for r in self.base_records if r.get("ground_truth") == "PortScan"]
        bruteforce = [r for r in self.base_records if r.get("ground_truth") == "BruteForce"]

        self._streams["heldout_mixed"] = _reindex_records(self.base_records)
        self._stream_meta["heldout_mixed"] = (
            "Held-Out Mixed (Chronological)",
            "All 600 unseen held-out CICIDS2017 test flows in chronological order.",
            False,
        )

        self._streams["ddos_wave"] = _interleave_attack_scenario(
            benign, ddos, lead_in=28, tail_out=24, burst_benign_ratio=1, seed=101
        )
        self._stream_meta["ddos_wave"] = (
            "DDoS / SYN Flood Wave",
            "Calm baseline traffic suddenly hit by a concentrated multi-source DDoS wave.",
            False,
        )

        self._streams["portscan_sweep"] = _interleave_attack_scenario(
            benign, portscan, lead_in=24, tail_out=20, burst_benign_ratio=1, seed=202
        )
        self._stream_meta["portscan_sweep"] = (
            "PortScan Recon Sweep",
            "Baseline network activity interrupted by rapid zero-payload SYN/RST port sweeps.",
            False,
        )

        self._streams["bruteforce_campaign"] = _interleave_attack_scenario(
            benign, bruteforce, lead_in=24, tail_out=24, burst_benign_ratio=2, seed=303
        )
        self._stream_meta["bruteforce_campaign"] = (
            "SSH / FTP BruteForce Campaign",
            "Corporate baseline mixed with sustained Patator credential-stuffing loops and benign retries.",
            False,
        )

        self.shuffle_randomized_stream(seed=404)

    def shuffle_randomized_stream(self, seed: int | None = None) -> StreamSummary:
        """Create a fresh randomized ordering of unseen held-out flows for repeat demos."""
        self._shuffle_counter += 1
        actual_seed = seed if seed is not None else (random.SystemRandom().randint(1, 999_999))
        rng = random.Random(actual_seed)
        shuffled = list(self.base_records)
        rng.shuffle(shuffled)
        # Keep a snappy 240-flow slice with fresh ordering every shuffle
        self._streams["randomized_live"] = _reindex_records(shuffled[: min(240, len(shuffled))])
        self._stream_meta["randomized_live"] = (
            f"Live Randomized Stream (#{self._shuffle_counter - 1})",
            "Freshly shuffled slice of unseen held-out flows; click Shuffle for a new sequence.",
            False,
        )
        return self._summarize_stream("randomized_live")

    @property
    def total_flows(self) -> int:
        return len(self.base_records)

    def _summarize_stream(self, stream_id: str) -> StreamSummary:
        recs = self._streams.get(stream_id, [])
        name, desc, is_custom = self._stream_meta.get(
            stream_id, (stream_id, "", False)
        )
        gt_counts = Counter(str(r.get("ground_truth", "UNLABELED")) for r in recs)
        return StreamSummary(
            id=stream_id,
            name=name,
            description=desc,
            total_flows=len(recs),
            ground_truth_counts=dict(gt_counts),
            is_custom=is_custom,
        )

    def list_streams(self) -> list[StreamSummary]:
        order = [
            "heldout_mixed",
            "ddos_wave",
            "portscan_sweep",
            "bruteforce_campaign",
            "randomized_live",
        ]
        if "uploaded_csv" in self._streams:
            order.insert(0, "uploaded_csv")
        return [self._summarize_stream(sid) for sid in order if sid in self._streams]

    def info(self, stream_id: str = "heldout_mixed") -> dict[str, Any]:
        recs = self._streams.get(stream_id, self.base_records)
        gt_counts = Counter(r.get("ground_truth", "UNKNOWN") for r in recs)
        first_ts = recs[0]["context"].get("timestamp", "") if recs else ""
        last_ts = recs[-1]["context"].get("timestamp", "") if recs else ""
        return {
            "stream_id": stream_id,
            "total_flows": len(recs),
            "ground_truth_counts": dict(gt_counts),
            "start_timestamp": first_ts,
            "end_timestamp": last_ts,
            "available_streams": [s.model_dump() for s in self.list_streams()],
        }

    def get_batch(
        self,
        *,
        offset: int,
        limit: int,
        detector: TrafficDetector,
        stream_id: str = "heldout_mixed",
    ) -> ReplayBatchResponse:
        records = self._streams.get(stream_id)
        if records is None:
            stream_id = "heldout_mixed"
            records = self._streams.get("heldout_mixed", self.base_records)

        total = len(records)
        safe_offset = max(0, min(offset, total))
        safe_limit = max(1, min(limit, 50))
        slice_records = records[safe_offset : safe_offset + safe_limit]

        feature_list = [r["features"] for r in slice_records]
        detections, batch_ms = detector.predict_batch(
            feature_list,
            shap_on_attacks_only=True,
        )

        items: list[ReplayFlowItem] = []
        for rec, det in zip(slice_records, detections):
            items.append(
                ReplayFlowItem(
                    seq_id=int(rec["seq_id"]),
                    context=FlowContext(**rec["context"]),
                    ground_truth=str(rec.get("ground_truth", "UNLABELED")),
                    raw_label=str(rec.get("raw_label", "UNLABELED")),
                    features=rec["features"],
                    detection=det,
                )
            )

        next_offset = safe_offset + len(items)
        return ReplayBatchResponse(
            stream_id=stream_id,
            offset=safe_offset,
            limit=safe_limit,
            returned=len(items),
            total_flows=total,
            has_more=next_offset < total,
            batch_inference_ms=batch_ms,
            flows=items,
        )

    def ingest_raw_csv(
        self,
        *,
        filename: str,
        csv_text: str,
        feature_names: list[str],
        max_rows: int = 1500,
    ) -> CsvIngestResponse:
        """Ingest and clean a raw CICIDS2017-schema CSV in memory into stream `uploaded_csv`."""
        try:
            df = pd.read_csv(io.StringIO(csv_text), nrows=max_rows + 300, low_memory=False)
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV: {exc}") from exc

        if df.empty:
            raise ValueError("Uploaded CSV contains no data rows.")

        raw_rows = len(df)
        # 1. Strip whitespace & deduplicate headers (classic CICIDS2017 quirk)
        df.columns = [str(c).strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()]

        # 2. Drop duplicate CICFlowMeter column if present
        dup_cols = [c for c in DUPLICATE_CICFLOWMETER_COLUMNS if c in df.columns]
        if dup_cols:
            df = df.drop(columns=dup_cols)

        # 3. Detect optional ground-truth label column (unlabeled raw CSVs are fully supported)
        label_col = None
        for candidate in ("Label", "label", "Attack", "Class"):
            if candidate in df.columns:
                label_col = candidate
                break

        has_labels = label_col is not None
        if label_col is not None:
            raw_labels = df[label_col].astype(str).str.strip()
            canonical_labels = raw_labels.map(lambda s: normalize_raw_label(s) or "UNKNOWN")
        else:
            raw_labels = pd.Series(["UNLABELED"] * len(df), index=df.index)
            canonical_labels = pd.Series(["UNLABELED"] * len(df), index=df.index)

        # 4. Separate identifier/leakage columns strictly for display context
        dropped_id_cols = sorted([c for c in df.columns if c in IDENTIFIER_AND_LEAKAGE_COLUMNS])
        meta_df = pd.DataFrame(index=df.index)
        for col in dropped_id_cols:
            meta_df[col] = df[col].astype(str)
        meta_df["__raw_label"] = raw_labels
        meta_df["__canonical_label"] = canonical_labels

        # 5. Match behavioral numeric features required by the trained XGBoost booster
        matched_cols = [c for c in feature_names if c in df.columns]
        if len(matched_cols) < 5:
            raise ValueError(
                f"CSV matched only {len(matched_cols)} of {len(feature_names)} expected CICIDS2017 "
                f"behavioral columns. Found headers: {list(df.columns[:12])}"
            )
        missing_cols = [c for c in feature_names if c not in df.columns]

        X_present = df[matched_cols].apply(pd.to_numeric, errors="coerce")
        X_present = X_present.replace([np.inf, -np.inf], np.nan)
        bad_inf_nan = X_present.isna().any(axis=1)
        dropped_inf_nan = int(bad_inf_nan.sum())
        X_present = X_present.loc[~bad_inf_nan].reset_index(drop=True)
        meta_df = meta_df.loc[~bad_inf_nan].reset_index(drop=True)

        # 6. Filter negative Flow Duration / negative rate CICFlowMeter bugs
        neg_mask = pd.Series(False, index=X_present.index)
        for col in ("Flow Duration", "Flow Bytes/s", "Flow Packets/s"):
            if col in X_present.columns:
                neg_mask = neg_mask | (X_present[col] < 0)
        dropped_negative = int(neg_mask.sum())
        if dropped_negative > 0:
            X_present = X_present.loc[~neg_mask].reset_index(drop=True)
            meta_df = meta_df.loc[~neg_mask].reset_index(drop=True)

        # 7. Deduplicate exact behavioral rows
        dup_mask = X_present.duplicated(keep="first")
        dropped_dupes = int(dup_mask.sum())
        if dropped_dupes > 0:
            X_present = X_present.loc[~dup_mask].reset_index(drop=True)
            meta_df = meta_df.loc[~dup_mask].reset_index(drop=True)

        if X_present.empty:
            raise ValueError(
                "Zero clean flows remained after removing Inf/NaN, negative-duration, and duplicate rows."
            )

        # Cap to max_rows to keep memory bounded
        if len(X_present) > max_rows:
            X_present = X_present.iloc[:max_rows].reset_index(drop=True)
            meta_df = meta_df.iloc[:max_rows].reset_index(drop=True)

        # Build replay records matching exact schema
        records: list[dict[str, Any]] = []
        clean_name = Path(filename).name[:64] or "uploaded_flows.csv"
        for idx in range(len(X_present)):
            seq_id = idx + 1
            mrow = meta_df.iloc[idx]
            frow = X_present.iloc[idx]

            def _meta(candidates: tuple[str, ...], default: str) -> str:
                for c in candidates:
                    if c in meta_df.columns:
                        val = str(mrow[c]).strip()
                        if val and val.lower() != "nan":
                            return val
                return default

            features_dict: dict[str, float] = {}
            for fname in feature_names:
                if fname in X_present.columns:
                    features_dict[fname] = round(float(frow[fname]), 4)
                else:
                    features_dict[fname] = 0.0

            records.append(
                {
                    "seq_id": seq_id,
                    "context": {
                        "flow_id": _meta(("Flow ID",), f"CSV-{seq_id:05d}"),
                        "timestamp": _meta(("Timestamp",), f"Row {seq_id}"),
                        "src_ip": _meta(("Source IP", "Src IP"), "raw-csv"),
                        "dst_ip": _meta(("Destination IP", "Dst IP"), "raw-csv"),
                        "src_port": _meta(("Source Port", "Src Port"), "n/a"),
                        "dst_port": _meta(("Destination Port", "Dst Port"), "n/a"),
                        "source_file": clean_name,
                    },
                    "ground_truth": str(mrow["__canonical_label"]),
                    "raw_label": str(mrow["__raw_label"]),
                    "features": features_dict,
                }
            )

        self._streams["uploaded_csv"] = records
        self._uploaded_filename = clean_name
        self._stream_meta["uploaded_csv"] = (
            f"Uploaded CSV: {clean_name}",
            f"Custom raw CSV cleaned live ({raw_rows} raw -> {len(records)} clean flows).",
            True,
        )

        label_counts = dict(Counter(r["ground_truth"] for r in records))
        return CsvIngestResponse(
            stream_id="uploaded_csv",
            filename=clean_name,
            raw_rows=raw_rows,
            clean_flows=len(records),
            dropped_inf_nan_rows=dropped_inf_nan,
            dropped_negative_rows=dropped_negative,
            dropped_duplicate_rows=dropped_dupes,
            dropped_identifier_columns=dropped_id_cols,
            matched_feature_count=len(matched_cols),
            missing_features_defaulted=len(missing_cols),
            has_ground_truth_labels=has_labels,
            label_counts=label_counts,
        )

    def build_sample_raw_csv(self, feature_names: list[str], n_rows: int = 40) -> str:
        """Build a small raw CICIDS2017-format CSV (with authentic quirks) for live demo uploads."""
        rng = random.Random(77)
        picks: list[dict[str, Any]] = []
        for cls, quota in (("BENIGN", 22), ("DDoS", 7), ("PortScan", 6), ("BruteForce", 5)):
            pool = [r for r in self.base_records if r.get("ground_truth") == cls]
            if pool:
                picks.extend(rng.sample(pool, min(quota, len(pool))))
        rng.shuffle(picks)
        picks = picks[:n_rows]

        rows: list[dict[str, Any]] = []
        for rec in picks:
            ctx = rec["context"]
            row: dict[str, Any] = {
                "Flow ID": ctx.get("flow_id", "SAMPLE"),
                " Source IP": ctx.get("src_ip", "192.168.10.12"),
                " Source Port": ctx.get("src_port", "51000"),
                " Destination IP": ctx.get("dst_ip", "192.168.10.50"),
                " Destination Port": ctx.get("dst_port", "443"),
                " Timestamp": ctx.get("timestamp", "07/07/2017 15:10:00"),
            }
            for fname in feature_names:
                row[f" {fname}"] = rec["features"].get(fname, 0.0)
            row[" Fwd Header Length.1"] = rec["features"].get("Fwd Header Length", 0.0)
            row[" Label"] = rec.get("raw_label", rec.get("ground_truth", "BENIGN"))
            rows.append(row)

        df = pd.DataFrame(rows)
        # Inject 2 authentic Inf/NaN rows, 1 negative duration row, and 2 exact duplicates
        if len(df) >= 6:
            inf_row = df.iloc[0].copy()
            inf_row[" Flow Duration"] = 0.0
            inf_row[" Flow Bytes/s"] = np.inf
            inf_row[" Flow Packets/s"] = np.inf

            nan_row = df.iloc[1].copy()
            nan_row[" Flow Bytes/s"] = np.nan

            neg_row = df.iloc[2].copy()
            neg_row[" Flow Duration"] = -142.0

            df = pd.concat(
                [df, pd.DataFrame([inf_row, nan_row, neg_row, df.iloc[3], df.iloc[4]])],
                ignore_index=True,
            )

        return df.to_csv(index=False)
