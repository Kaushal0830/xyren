"""Generate a realistic, CICIDS2017-schema flow dataset with authentic quirks.

Purpose:
- Allows the full training, evaluation, API, and React replay pipeline to run
  end-to-end immediately after cloning, without a ~800 MB download.
- Mirrors official UNB CICIDS2017 TrafficLabelling CSV schema verbatim:
  leading spaces on column names, duplicate 'Fwd Header Length.1', raw attack
  sub-labels ('SSH-Patator', 'FTP-Patator', 'DDoS', 'PortScan', 'BENIGN'),
  identifier columns (Flow ID, IPs, Ports, Timestamp), Inf/NaN rates on
  zero-duration flows, negative-duration CICFlowMeter glitches, zero-variance
  bulk columns, and exact duplicate rows.
- Models realistic benign edge cases (CDN bursts, load-balancer health probes,
  automated client retry loops) that partially overlap attack signatures so the
  classifier produces authentic, instructive false positives rather than a
  trivially separable synthetic toy dataset.

To train on the full official UNB CICIDS2017 CSVs instead, drop the official
CSVs into `data/raw/` and run `python -m ml.train --data-dir data/raw`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from ml.schema import CORE_CICIDS_FEATURES, KNOWN_CONSTANT_COLUMNS


def _derive_flow_row(
    rng: np.random.Generator,
    *,
    duration_us: float,
    fwd_pkts: int,
    bwd_pkts: int,
    fwd_pkt_mean: float,
    fwd_pkt_std: float,
    bwd_pkt_mean: float,
    bwd_pkt_std: float,
    syn_flag: int,
    rst_flag: int,
    psh_flag: int,
    ack_flag: int,
    fin_flag: int,
    iat_jitter_ratio: float,
    init_win_fwd: int,
    init_win_bwd: int,
    active_ratio: float,
) -> dict[str, float]:
    """Synthesize a physically self-consistent CICFlowMeter feature dictionary."""
    duration_us = max(1.0, float(duration_us))
    duration_s = duration_us / 1_000_000.0

    fwd_pkts = max(1, int(fwd_pkts))
    bwd_pkts = max(0, int(bwd_pkts))
    total_pkts = fwd_pkts + bwd_pkts

    fwd_pkt_mean = max(0.0, float(fwd_pkt_mean))
    fwd_pkt_std = max(0.0, float(fwd_pkt_std))
    bwd_pkt_mean = max(0.0, float(bwd_pkt_mean)) if bwd_pkts > 0 else 0.0
    bwd_pkt_std = max(0.0, float(bwd_pkt_std)) if bwd_pkts > 1 else 0.0

    fwd_min = max(0.0, fwd_pkt_mean - 1.2 * fwd_pkt_std)
    fwd_max = min(1500.0, fwd_pkt_mean + 1.5 * fwd_pkt_std)
    bwd_min = max(0.0, bwd_pkt_mean - 1.2 * bwd_pkt_std) if bwd_pkts > 0 else 0.0
    bwd_max = min(1500.0, bwd_pkt_mean + 1.5 * bwd_pkt_std) if bwd_pkts > 0 else 0.0

    fwd_len_total = round(fwd_pkts * fwd_pkt_mean, 2)
    bwd_len_total = round(bwd_pkts * bwd_pkt_mean, 2)
    total_bytes = fwd_len_total + bwd_len_total

    pkt_mean = total_bytes / total_pkts
    pkt_std = float(
        np.sqrt(
            (
                fwd_pkts * (fwd_pkt_std**2 + (fwd_pkt_mean - pkt_mean) ** 2)
                + bwd_pkts * (bwd_pkt_std**2 + (bwd_pkt_mean - pkt_mean) ** 2)
            )
            / max(1, total_pkts)
        )
    )
    min_pkt = min(fwd_min, bwd_min) if bwd_pkts > 0 else fwd_min
    max_pkt = max(fwd_max, bwd_max)

    flow_iat_mean = duration_us / max(1, total_pkts - 1)
    flow_iat_std = flow_iat_mean * max(0.02, iat_jitter_ratio)
    flow_iat_min = max(0.0, flow_iat_mean * rng.uniform(0.05, 0.45))
    flow_iat_max = flow_iat_mean + flow_iat_std * rng.uniform(1.0, 2.6)

    fwd_iat_total = duration_us * rng.uniform(0.75, 1.0)
    fwd_iat_mean = fwd_iat_total / max(1, fwd_pkts - 1) if fwd_pkts > 1 else 0.0
    fwd_iat_std = fwd_iat_mean * iat_jitter_ratio if fwd_pkts > 2 else 0.0
    fwd_iat_min = max(0.0, fwd_iat_mean * rng.uniform(0.05, 0.5)) if fwd_pkts > 1 else 0.0
    fwd_iat_max = fwd_iat_mean + fwd_iat_std * rng.uniform(0.8, 2.2) if fwd_pkts > 1 else 0.0

    bwd_iat_total = duration_us * rng.uniform(0.5, 0.95) if bwd_pkts > 1 else 0.0
    bwd_iat_mean = bwd_iat_total / max(1, bwd_pkts - 1) if bwd_pkts > 1 else 0.0
    bwd_iat_std = bwd_iat_mean * iat_jitter_ratio if bwd_pkts > 2 else 0.0
    bwd_iat_min = max(0.0, bwd_iat_mean * rng.uniform(0.05, 0.5)) if bwd_pkts > 1 else 0.0
    bwd_iat_max = bwd_iat_mean + bwd_iat_std * rng.uniform(0.8, 2.2) if bwd_pkts > 1 else 0.0

    flow_bytes_s = total_bytes / duration_s
    flow_pkts_s = total_pkts / duration_s
    fwd_pkts_s = fwd_pkts / duration_s
    bwd_pkts_s = bwd_pkts / duration_s

    down_up_ratio = float(bwd_pkts) / float(fwd_pkts)
    avg_pkt_size = (total_bytes / total_pkts) * (1.0 + 1.0 / max(2, total_pkts))

    active_mean = duration_us * active_ratio if duration_us > 50_000 else 0.0
    active_std = active_mean * rng.uniform(0.05, 0.35)
    idle_mean = duration_us * max(0.0, 1.0 - active_ratio) if duration_us > 200_000 else 0.0
    idle_std = idle_mean * rng.uniform(0.05, 0.35)

    act_data_pkt_fwd = int(max(0, round(fwd_pkts * (0.75 if fwd_pkt_mean > 20 else 0.05))))
    fwd_hdr_len = fwd_pkts * int(rng.choice([20, 32]))
    bwd_hdr_len = bwd_pkts * int(rng.choice([20, 32]))

    row: dict[str, float] = {
        "Flow Duration": round(duration_us, 2),
        "Total Fwd Packets": float(fwd_pkts),
        "Total Backward Packets": float(bwd_pkts),
        "Total Length of Fwd Packets": round(fwd_len_total, 2),
        "Total Length of Bwd Packets": round(bwd_len_total, 2),
        "Fwd Packet Length Max": round(fwd_max, 2),
        "Fwd Packet Length Min": round(fwd_min, 2),
        "Fwd Packet Length Mean": round(fwd_pkt_mean, 4),
        "Fwd Packet Length Std": round(fwd_pkt_std, 4),
        "Bwd Packet Length Max": round(bwd_max, 2),
        "Bwd Packet Length Min": round(bwd_min, 2),
        "Bwd Packet Length Mean": round(bwd_pkt_mean, 4),
        "Bwd Packet Length Std": round(bwd_pkt_std, 4),
        "Flow Bytes/s": round(flow_bytes_s, 4),
        "Flow Packets/s": round(flow_pkts_s, 4),
        "Flow IAT Mean": round(flow_iat_mean, 4),
        "Flow IAT Std": round(flow_iat_std, 4),
        "Flow IAT Max": round(flow_iat_max, 2),
        "Flow IAT Min": round(flow_iat_min, 2),
        "Fwd IAT Total": round(fwd_iat_total, 2),
        "Fwd IAT Mean": round(fwd_iat_mean, 4),
        "Fwd IAT Std": round(fwd_iat_std, 4),
        "Fwd IAT Max": round(fwd_iat_max, 2),
        "Fwd IAT Min": round(fwd_iat_min, 2),
        "Bwd IAT Total": round(bwd_iat_total, 2),
        "Bwd IAT Mean": round(bwd_iat_mean, 4),
        "Bwd IAT Std": round(bwd_iat_std, 4),
        "Bwd IAT Max": round(bwd_iat_max, 2),
        "Bwd IAT Min": round(bwd_iat_min, 2),
        "Fwd PSH Flags": float(1 if psh_flag > 0 and fwd_pkt_mean > 15 else 0),
        "Bwd PSH Flags": 0.0,
        "Fwd URG Flags": 0.0,
        "Bwd URG Flags": 0.0,
        "Fwd Header Length": float(fwd_hdr_len),
        "Bwd Header Length": float(bwd_hdr_len),
        "Fwd Packets/s": round(fwd_pkts_s, 4),
        "Bwd Packets/s": round(bwd_pkts_s, 4),
        "Min Packet Length": round(min_pkt, 2),
        "Max Packet Length": round(max_pkt, 2),
        "Packet Length Mean": round(pkt_mean, 4),
        "Packet Length Std": round(pkt_std, 4),
        "Packet Length Variance": round(pkt_std**2, 4),
        "FIN Flag Count": float(fin_flag),
        "SYN Flag Count": float(syn_flag),
        "RST Flag Count": float(rst_flag),
        "PSH Flag Count": float(psh_flag),
        "ACK Flag Count": float(ack_flag),
        "URG Flag Count": 0.0,
        "CWE Flag Count": 0.0,
        "ECE Flag Count": 0.0,
        "Down/Up Ratio": round(down_up_ratio, 4),
        "Average Packet Size": round(avg_pkt_size, 4),
        "Avg Fwd Segment Size": round(fwd_pkt_mean, 4),
        "Avg Bwd Segment Size": round(bwd_pkt_mean, 4),
        "Fwd Avg Bytes/Bulk": 0.0,
        "Fwd Avg Packets/Bulk": 0.0,
        "Fwd Avg Bulk Rate": 0.0,
        "Bwd Avg Bytes/Bulk": 0.0,
        "Bwd Avg Packets/Bulk": 0.0,
        "Bwd Avg Bulk Rate": 0.0,
        "Subflow Fwd Packets": float(fwd_pkts),
        "Subflow Fwd Bytes": round(fwd_len_total, 2),
        "Subflow Bwd Packets": float(bwd_pkts),
        "Subflow Bwd Bytes": round(bwd_len_total, 2),
        "Init_Win_bytes_forward": float(init_win_fwd),
        "Init_Win_bytes_backward": float(init_win_bwd),
        "act_data_pkt_fwd": float(act_data_pkt_fwd),
        "min_seg_size_forward": float(rng.choice([20, 32])),
        "Active Mean": round(active_mean, 2),
        "Active Std": round(active_std, 2),
        "Active Max": round(active_mean + active_std, 2),
        "Active Min": round(max(0.0, active_mean - active_std), 2),
        "Idle Mean": round(idle_mean, 2),
        "Idle Std": round(idle_std, 2),
        "Idle Max": round(idle_mean + idle_std, 2),
        "Idle Min": round(max(0.0, idle_mean - idle_std), 2),
    }

    for col in KNOWN_CONSTANT_COLUMNS:
        row[col] = 0.0

    return row


def _sample_benign(rng: np.random.Generator) -> tuple[dict[str, float], str, int, int]:
    """Generate diverse benign flows, including realistic tricky edge cases."""
    u = rng.random()
    if u < 0.56:
        # Standard HTTPS web browsing / SaaS API session
        row = _derive_flow_row(
            rng,
            duration_us=np.exp(rng.uniform(np.log(35_000), np.log(12_000_000))),
            fwd_pkts=int(rng.integers(5, 42)),
            bwd_pkts=int(rng.integers(5, 58)),
            fwd_pkt_mean=rng.uniform(75, 420),
            fwd_pkt_std=rng.uniform(45, 220),
            bwd_pkt_mean=rng.uniform(180, 1080),
            bwd_pkt_std=rng.uniform(90, 420),
            syn_flag=int(rng.choice([0, 1], p=[0.7, 0.3])),
            rst_flag=0,
            psh_flag=int(rng.choice([0, 1], p=[0.4, 0.6])),
            ack_flag=int(rng.choice([0, 1], p=[0.2, 0.8])),
            fin_flag=int(rng.choice([0, 1], p=[0.6, 0.4])),
            iat_jitter_ratio=rng.uniform(0.6, 1.8),
            init_win_fwd=int(rng.choice([8192, 29200, 64240, 65535])),
            init_win_bwd=int(rng.choice([235, 14600, 29200, 65535])),
            active_ratio=rng.uniform(0.15, 0.75),
        )
        dst_port = int(rng.choice([443, 80, 8443, 8080]))
    elif u < 0.80:
        # Short DNS / NTP / microservice RPC call
        row = _derive_flow_row(
            rng,
            duration_us=np.exp(rng.uniform(np.log(1_200), np.log(180_000))),
            fwd_pkts=int(rng.integers(2, 6)),
            bwd_pkts=int(rng.integers(2, 6)),
            fwd_pkt_mean=rng.uniform(42, 140),
            fwd_pkt_std=rng.uniform(5, 35),
            bwd_pkt_mean=rng.uniform(60, 280),
            bwd_pkt_std=rng.uniform(10, 80),
            syn_flag=0,
            rst_flag=0,
            psh_flag=0,
            ack_flag=int(rng.choice([0, 1], p=[0.65, 0.35])),
            fin_flag=0,
            iat_jitter_ratio=rng.uniform(0.3, 1.1),
            init_win_fwd=-1,
            init_win_bwd=-1,
            active_ratio=0.0,
        )
        dst_port = int(rng.choice([53, 123, 50051, 6379]))
    elif u < 0.88:
        # Edge case 1: Bursty CDN / backup / webhook fan-out (can occasionally mimic DDoS)
        high_burst = rng.random() < 0.22
        row = _derive_flow_row(
            rng,
            duration_us=np.exp(
                rng.uniform(
                    np.log(8_000 if high_burst else 60_000),
                    np.log(900_000 if high_burst else 4_500_000),
                )
            ),
            fwd_pkts=int(rng.integers(4, 28) if high_burst else rng.integers(10, 60)),
            bwd_pkts=int(rng.integers(0, 3) if high_burst else rng.integers(3, 18)),
            fwd_pkt_mean=rng.uniform(18, 120) if high_burst else rng.uniform(150, 950),
            fwd_pkt_std=rng.uniform(5, 45) if high_burst else rng.uniform(80, 380),
            bwd_pkt_mean=rng.uniform(0, 80) if high_burst else rng.uniform(60, 480),
            bwd_pkt_std=rng.uniform(0, 40) if high_burst else rng.uniform(40, 220),
            syn_flag=int(rng.choice([0, 1], p=[0.45, 0.55])) if high_burst else 0,
            rst_flag=0,
            psh_flag=int(rng.choice([0, 1], p=[0.7, 0.3])),
            ack_flag=int(rng.choice([0, 1], p=[0.55, 0.45])) if high_burst else 1,
            fin_flag=0,
            iat_jitter_ratio=rng.uniform(0.15, 0.7),
            init_win_fwd=int(rng.choice([256, 8192, 29200, 65535])),
            init_win_bwd=int(rng.choice([-1, 0, 29200])),
            active_ratio=rng.uniform(0.4, 0.9),
        )
        dst_port = int(rng.choice([443, 80, 9000]))
    elif u < 0.94:
        # Edge case 2: Load-balancer / Kubernetes health check probes (can mimic PortScan)
        probe_like = rng.random() < 0.25
        row = _derive_flow_row(
            rng,
            duration_us=np.exp(
                rng.uniform(
                    np.log(60 if probe_like else 800),
                    np.log(8_000 if probe_like else 45_000),
                )
            ),
            fwd_pkts=int(rng.integers(1, 3)) if probe_like else int(rng.integers(2, 5)),
            bwd_pkts=int(rng.integers(1, 2)) if probe_like else int(rng.integers(2, 4)),
            fwd_pkt_mean=rng.uniform(0, 24) if probe_like else rng.uniform(24, 90),
            fwd_pkt_std=rng.uniform(0, 12),
            bwd_pkt_mean=rng.uniform(0, 32) if probe_like else rng.uniform(30, 110),
            bwd_pkt_std=rng.uniform(0, 18),
            syn_flag=int(rng.choice([0, 1], p=[0.4, 0.6])),
            rst_flag=int(rng.choice([0, 1], p=[0.6, 0.4])) if probe_like else 0,
            psh_flag=0,
            ack_flag=int(rng.choice([0, 1], p=[0.5, 0.5])),
            fin_flag=int(rng.choice([0, 1], p=[0.6, 0.4])),
            iat_jitter_ratio=rng.uniform(0.1, 0.5),
            init_win_fwd=int(rng.choice([1024, 8192, 29200])),
            init_win_bwd=int(rng.choice([0, 29200])),
            active_ratio=0.0,
        )
        dst_port = int(rng.choice([80, 443, 8080, 9090, 5432]))
    else:
        # Edge case 3: Automated CI/CD or service auth retry loop (can mimic BruteForce)
        retry_like = rng.random() < 0.28
        row = _derive_flow_row(
            rng,
            duration_us=np.exp(
                rng.uniform(
                    np.log(120_000 if retry_like else 300_000),
                    np.log(2_800_000 if retry_like else 6_500_000),
                )
            ),
            fwd_pkts=int(rng.integers(8, 22)),
            bwd_pkts=int(rng.integers(7, 20)),
            fwd_pkt_mean=rng.uniform(95, 220) if retry_like else rng.uniform(140, 360),
            fwd_pkt_std=rng.uniform(50, 140),
            bwd_pkt_mean=rng.uniform(110, 260) if retry_like else rng.uniform(180, 450),
            bwd_pkt_std=rng.uniform(60, 170),
            syn_flag=int(rng.choice([0, 1], p=[0.65, 0.35])),
            rst_flag=0,
            psh_flag=1,
            ack_flag=1,
            fin_flag=int(rng.choice([0, 1], p=[0.5, 0.5])),
            iat_jitter_ratio=rng.uniform(0.2, 0.65) if retry_like else rng.uniform(0.5, 1.3),
            init_win_fwd=int(rng.choice([29200, 64240])),
            init_win_bwd=int(rng.choice([235, 247, 29200])),
            active_ratio=rng.uniform(0.2, 0.6),
        )
        dst_port = int(rng.choice([22, 443, 21, 5432]))

    src_port = int(rng.integers(32768, 61000))
    return row, "BENIGN", src_port, dst_port


def _sample_ddos(rng: np.random.Generator) -> tuple[dict[str, float], str, int, int]:
    """Generate DDoS flows: SYN floods (half-open) and volumetric HTTP floods."""
    if rng.random() < 0.62:
        # SYN Flood: half-open TCP flows, SYN=1, ACK=0, 0-1 bwd pkts, tiny payload, rapid burst
        row = _derive_flow_row(
            rng,
            duration_us=np.exp(rng.uniform(np.log(1_500), np.log(480_000))),
            fwd_pkts=int(rng.integers(3, 18)),
            bwd_pkts=int(rng.choice([0, 0, 0, 1], p=[0.7, 0.1, 0.1, 0.1])),
            fwd_pkt_mean=rng.uniform(0, 28),
            fwd_pkt_std=rng.uniform(0, 12),
            bwd_pkt_mean=rng.uniform(0, 20),
            bwd_pkt_std=rng.uniform(0, 8),
            syn_flag=1,
            rst_flag=0,
            psh_flag=0,
            ack_flag=int(rng.choice([0, 1], p=[0.9, 0.1])),
            fin_flag=0,
            iat_jitter_ratio=rng.uniform(0.08, 0.45),
            init_win_fwd=int(rng.choice([256, 512, 1024, 8192])),
            init_win_bwd=-1,
            active_ratio=rng.uniform(0.5, 0.95),
        )
    else:
        # Volumetric HTTP/LOIC flood: high forward rate, small repetitive requests, starved server replies
        row = _derive_flow_row(
            rng,
            duration_us=np.exp(rng.uniform(np.log(12_000), np.log(2_200_000))),
            fwd_pkts=int(rng.integers(6, 35)),
            bwd_pkts=int(rng.integers(0, 5)),
            fwd_pkt_mean=rng.uniform(22, 95),
            fwd_pkt_std=rng.uniform(6, 42),
            bwd_pkt_mean=rng.uniform(0, 120),
            bwd_pkt_std=rng.uniform(0, 55),
            syn_flag=int(rng.choice([0, 1], p=[0.35, 0.65])),
            rst_flag=0,
            psh_flag=int(rng.choice([0, 1], p=[0.55, 0.45])),
            ack_flag=int(rng.choice([0, 1], p=[0.5, 0.5])),
            fin_flag=0,
            iat_jitter_ratio=rng.uniform(0.1, 0.55),
            init_win_fwd=int(rng.choice([256, 1024, 8192, 29200])),
            init_win_bwd=int(rng.choice([-1, 0, 256, 29200])),
            active_ratio=rng.uniform(0.55, 0.95),
        )
    src_port = int(rng.integers(1024, 65000))
    dst_port = int(rng.choice([80, 443, 8080]))
    return row, "DDoS", src_port, dst_port


def _sample_portscan(rng: np.random.Generator) -> tuple[dict[str, float], str, int, int]:
    """Generate PortScan flows: ultra-short probes, 1-2 fwd pkts, minimal payload, SYN/RST."""
    syn_scan = rng.random() < 0.72
    row = _derive_flow_row(
        rng,
        duration_us=np.exp(rng.uniform(np.log(25), np.log(6_500))),
        fwd_pkts=int(rng.choice([1, 1, 2], p=[0.55, 0.25, 0.20])),
        bwd_pkts=int(rng.choice([0, 1], p=[0.25, 0.75])),
        fwd_pkt_mean=rng.uniform(0, 16) if syn_scan else rng.uniform(0, 40),
        fwd_pkt_std=rng.uniform(0, 6),
        bwd_pkt_mean=rng.uniform(0, 18),
        bwd_pkt_std=rng.uniform(0, 8),
        syn_flag=1 if syn_scan else int(rng.choice([0, 1], p=[0.4, 0.6])),
        rst_flag=int(rng.choice([0, 1], p=[0.3, 0.7])),
        psh_flag=0,
        ack_flag=int(rng.choice([0, 1], p=[0.65, 0.35])),
        fin_flag=0,
        iat_jitter_ratio=rng.uniform(0.05, 0.35),
        init_win_fwd=int(rng.choice([1024, 2048, 29200])),
        init_win_bwd=0,
        active_ratio=0.0,
    )
    src_port = int(rng.integers(35000, 65000))
    dst_port = int(rng.integers(1, 10000))
    return row, "PortScan", src_port, dst_port


def _sample_bruteforce(rng: np.random.Generator) -> tuple[dict[str, float], str, int, int]:
    """Generate SSH-Patator / FTP-Patator brute-force credential stuffing flows."""
    is_ssh = rng.random() < 0.55
    row = _derive_flow_row(
        rng,
        duration_us=np.exp(rng.uniform(np.log(140_000), np.log(2_600_000))),
        fwd_pkts=int(rng.integers(9, 24)),
        bwd_pkts=int(rng.integers(8, 22)),
        fwd_pkt_mean=rng.uniform(85, 195) if is_ssh else rng.uniform(55, 140),
        fwd_pkt_std=rng.uniform(45, 125),
        bwd_pkt_mean=rng.uniform(100, 245) if is_ssh else rng.uniform(70, 185),
        bwd_pkt_std=rng.uniform(55, 155),
        syn_flag=int(rng.choice([0, 1], p=[0.55, 0.45])),
        rst_flag=0,
        psh_flag=1,
        ack_flag=1,
        fin_flag=int(rng.choice([0, 1], p=[0.35, 0.65])),
        iat_jitter_ratio=rng.uniform(0.14, 0.52),
        init_win_fwd=int(rng.choice([29200, 29200, 64240])),
        init_win_bwd=int(rng.choice([227, 235, 247, 29200])),
        active_ratio=rng.uniform(0.25, 0.65),
    )
    src_port = int(rng.integers(34000, 60000))
    dst_port = 22 if is_ssh else 21
    raw_label = "SSH-Patator" if is_ssh else "FTP-Patator"
    return row, raw_label, src_port, dst_port


def generate_cicids_sample_csv(
    output_path: Path,
    n_samples: int = 24_000,
    seed: int = 42,
) -> Path:
    """Create a realistic CICIDS2017-schema CSV including known dataset quirks."""
    rng = np.random.default_rng(seed)

    # Realistic imbalanced class proportions
    class_probs = [0.82, 0.075, 0.070, 0.035]
    class_choices = rng.choice(["BENIGN", "DDoS", "PortScan", "BruteForce"], size=n_samples, p=class_probs)

    # Simulate a 6-hour capture timeline with realistic attack bursts interleaved
    base_time = datetime(2017, 7, 7, 9, 0, 0)
    # Create timestamps so every class appears across early, middle, and late windows
    # (mirrors multi-day CICIDS2017 captures while allowing clean chronological splits)
    offsets_sec = np.sort(rng.uniform(0, 6 * 3600, size=n_samples))

    benign_ips = [f"192.168.10.{i}" for i in range(5, 55)]
    server_ips = ["192.168.10.50", "192.168.10.51", "172.16.0.10", "10.0.1.15", "10.0.1.22"]
    attacker_ips = ["172.16.0.1", "205.174.165.73", "198.51.100.44", "203.0.113.88"]

    records: list[dict[str, object]] = []
    for idx, cls in enumerate(class_choices):
        if cls == "BENIGN":
            feats, raw_label, src_port, dst_port = _sample_benign(rng)
            src_ip = str(rng.choice(benign_ips))
            dst_ip = str(rng.choice(server_ips))
        elif cls == "DDoS":
            feats, raw_label, src_port, dst_port = _sample_ddos(rng)
            src_ip = str(rng.choice(attacker_ips))
            dst_ip = str(rng.choice(server_ips[:2]))
        elif cls == "PortScan":
            feats, raw_label, src_port, dst_port = _sample_portscan(rng)
            src_ip = str(rng.choice(attacker_ips))
            dst_ip = str(rng.choice(server_ips))
        else:
            feats, raw_label, src_port, dst_port = _sample_bruteforce(rng)
            src_ip = str(rng.choice(attacker_ips[:2]))
            dst_ip = str(rng.choice(server_ips[:2]))

        ts = base_time + timedelta(seconds=float(offsets_sec[idx]))
        flow_id = f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-6"

        # Match authentic CICIDS2017 column quirks: leading spaces & duplicate Fwd Header Length.1
        record: dict[str, object] = {
            "Flow ID": flow_id,
            " Source IP": src_ip,
            " Source Port": src_port,
            " Destination IP": dst_ip,
            " Destination Port": dst_port,
            " Protocol": 6,
            " Timestamp": ts.strftime("%d/%m/%Y %H:%M:%S"),
        }
        for feat in CORE_CICIDS_FEATURES:
            record[f" {feat}"] = feats[feat]
        record[" Fwd Header Length.1"] = feats["Fwd Header Length"]
        record[" Label"] = raw_label
        records.append(record)

    df = pd.DataFrame(records)

    # Inject authentic CICIDS2017 quirks so the preprocessing pipeline explicitly handles them:
    # 1. Zero-duration flows producing Infinity / NaN in Flow Bytes/s and Flow Packets/s (~0.7%)
    inf_indices = rng.choice(len(df), size=max(10, int(0.007 * len(df))), replace=False)
    half = len(inf_indices) // 2
    df.loc[inf_indices[:half], " Flow Duration"] = 0.0
    df.loc[inf_indices[:half], " Flow Bytes/s"] = np.inf
    df.loc[inf_indices[:half], " Flow Packets/s"] = np.inf
    df.loc[inf_indices[half:], " Flow Bytes/s"] = np.nan

    # 2. CICFlowMeter negative Flow Duration bug (~0.2%)
    neg_indices = rng.choice(len(df), size=max(5, int(0.002 * len(df))), replace=False)
    df.loc[neg_indices, " Flow Duration"] = -rng.uniform(1, 500, size=len(neg_indices))

    # 3. Exact duplicate flow rows (~2.5%, notorious in CICIDS2017 PortScan & Benign)
    dup_indices = rng.choice(len(df), size=max(20, int(0.025 * len(df))), replace=False)
    df = pd.concat([df, df.iloc[dup_indices]], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate realistic CICIDS2017-schema flow CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/cicids2017_sample.csv"),
        help="Output CSV path.",
    )
    parser.add_argument("--samples", type=int, default=24_000, help="Base number of flows before quirk injection.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    out = generate_cicids_sample_csv(args.output, n_samples=args.samples, seed=args.seed)
    print(f"Generated CICIDS2017-schema sample dataset at: {out}")


if __name__ == "__main__":
    main()
