"""Chronological CICIDS2017 held-out test flow replay store."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from backend.app.detector import TrafficDetector
from backend.app.schemas import FlowContext, ReplayBatchResponse, ReplayFlowItem


class ReplayStore:
    """Loads exported held-out CICIDS2017 flows and scores batches live via XGBoost."""

    def __init__(self, replay_file: Path) -> None:
        self.replay_file = replay_file
        self.records: list[dict[str, Any]] = []
        if replay_file.exists():
            with replay_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        self.records.append(json.loads(line))

    @property
    def total_flows(self) -> int:
        return len(self.records)

    def info(self) -> dict[str, Any]:
        gt_counts = Counter(r.get("ground_truth", "UNKNOWN") for r in self.records)
        first_ts = self.records[0]["context"].get("timestamp", "") if self.records else ""
        last_ts = self.records[-1]["context"].get("timestamp", "") if self.records else ""
        return {
            "total_flows": self.total_flows,
            "ground_truth_counts": dict(gt_counts),
            "start_timestamp": first_ts,
            "end_timestamp": last_ts,
        }

    def get_batch(
        self,
        *,
        offset: int,
        limit: int,
        detector: TrafficDetector,
    ) -> ReplayBatchResponse:
        safe_offset = max(0, min(offset, self.total_flows))
        safe_limit = max(1, min(limit, 50))
        slice_records = self.records[safe_offset : safe_offset + safe_limit]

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
                    ground_truth=str(rec.get("ground_truth", "UNKNOWN")),
                    raw_label=str(rec.get("raw_label", "UNKNOWN")),
                    features=rec["features"],
                    detection=det,
                )
            )

        next_offset = safe_offset + len(items)
        return ReplayBatchResponse(
            offset=safe_offset,
            limit=safe_limit,
            returned=len(items),
            total_flows=self.total_flows,
            has_more=next_offset < self.total_flows,
            batch_inference_ms=batch_ms,
            flows=items,
        )
