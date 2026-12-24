"""Canonical CICIDS2017 schema, label taxonomy, and leakage column definitions.

Supports both official UNB CICIDS2017 CSV variants:
- TrafficLabelling/*.csv (includes Flow ID, Source/Dest IPs, Ports, Timestamp)
- MachineLearningCVE/*.csv (includes Destination Port, omits IPs/Timestamp)
"""

from __future__ import annotations

# Canonical 4-class taxonomy for the portfolio detection engine.
CLASS_NAMES: list[str] = ["BENIGN", "DDoS", "PortScan", "BruteForce"]
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Mapping from raw CICIDS2017 CSV labels (normalized lowercase, collapsed spaces)
# to our canonical classes. Unlisted classes (e.g. Heartbleed with 11 samples)
# are explicitly logged and excluded rather than silently mislabeled.
RAW_LABEL_MAP: dict[str, str] = {
    "benign": "BENIGN",
    # DDoS / DoS family
    "ddos": "DDoS",
    "dos hulk": "DDoS",
    "dos goldeneye": "DDoS",
    "dos slowloris": "DDoS",
    "dos slowhttptest": "DDoS",
    # PortScan
    "portscan": "PortScan",
    "port scan": "PortScan",
    # Brute Force family (note: raw CSVs contain en-dash or mojibake around "Brute Force")
    "ftp-patator": "BruteForce",
    "ssh-patator": "BruteForce",
    "brute force": "BruteForce",
    "bruteforce": "BruteForce",
    "web attack - brute force": "BruteForce",
    "web attack \u2013 brute force": "BruteForce",
    "web attack \x96 brute force": "BruteForce",
    "web attack ? brute force": "BruteForce",
}

# Columns that identify endpoints, sessions, or capture timing and MUST be dropped
# prior to modeling to avoid shortcut learning / testbed memorization.
# Example: in CICIDS2017, a single Kali attacker IP (172.16.0.1) launches attacks
# against fixed destination ports (80 for DDoS, 22 for SSH-Patator). Keeping IPs,
# ports, or timestamps lets tree models memorize lab topology instead of learning
# generalizable flow behavior.
IDENTIFIER_AND_LEAKAGE_COLUMNS: set[str] = {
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
}

# Known duplicate column emitted by CICFlowMeter in CICIDS2017 CSVs
DUPLICATE_CICFLOWMETER_COLUMNS: set[str] = {
    "Fwd Header Length.1",
}

# Known zero-variance columns in CICIDS2017 (still detected dynamically on train split)
KNOWN_CONSTANT_COLUMNS: list[str] = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

# Core behavioral flow features present across official CICIDS2017 CSVs
# (excluding Destination Port and duplicate Fwd Header Length.1).
CORE_CICIDS_FEATURES: list[str] = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]

# Concise human-readable descriptions used for TreeSHAP explanation prompts and FP reports
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "Flow Duration": "total flow duration in microseconds",
    "Total Fwd Packets": "packets sent from source to destination",
    "Total Backward Packets": "packets returned from destination to source",
    "Total Length of Fwd Packets": "total forward payload bytes",
    "Total Length of Bwd Packets": "total backward payload bytes",
    "Fwd Packet Length Mean": "mean forward packet size (bytes)",
    "Bwd Packet Length Mean": "mean backward packet size (bytes)",
    "Flow Bytes/s": "flow throughput in bytes per second",
    "Flow Packets/s": "packet rate in packets per second",
    "Flow IAT Mean": "mean inter-arrival time between packets (us)",
    "Flow IAT Std": "inter-arrival time jitter/std dev (us)",
    "Fwd IAT Mean": "mean forward inter-arrival time (us)",
    "Bwd IAT Mean": "mean backward inter-arrival time (us)",
    "SYN Flag Count": "TCP SYN flags observed in the flow",
    "RST Flag Count": "TCP RST (reset) flags observed in the flow",
    "PSH Flag Count": "TCP PSH (push data) flags observed in the flow",
    "ACK Flag Count": "TCP ACK flags observed in the flow",
    "FIN Flag Count": "TCP FIN flags observed in the flow",
    "Down/Up Ratio": "ratio of download (backward) to upload (forward) packets",
    "Average Packet Size": "mean packet size across the entire flow (bytes)",
    "Packet Length Mean": "mean packet length (bytes)",
    "Packet Length Std": "std dev of packet lengths (bytes)",
    "Fwd Packets/s": "forward packet rate (packets/sec)",
    "Bwd Packets/s": "backward packet rate (packets/sec)",
    "Init_Win_bytes_forward": "initial TCP window size sent forward (bytes)",
    "Init_Win_bytes_backward": "initial TCP window size returned backward (bytes)",
    "act_data_pkt_fwd": "forward packets carrying at least 1 byte of TCP payload",
    "Fwd PSH Flags": "PSH flags set in the forward direction",
    "Active Mean": "mean active burst duration (us)",
    "Idle Mean": "mean idle gap between bursts (us)",
}


def normalize_raw_label(raw_label: str) -> str | None:
    """Normalize a raw CICIDS2017 label string into one of CLASS_NAMES."""
    if raw_label is None:
        return None
    cleaned = " ".join(str(raw_label).strip().lower().split())
    if cleaned in RAW_LABEL_MAP:
        return RAW_LABEL_MAP[cleaned]
    # Handle encoding corruption in "Web Attack ? Brute Force" variants
    if "brute force" in cleaned or "patator" in cleaned:
        return "BruteForce"
    if "portscan" in cleaned or "port scan" in cleaned:
        return "PortScan"
    if "ddos" in cleaned or cleaned.startswith("dos "):
        return "DDoS"
    if cleaned == "benign":
        return "BENIGN"
    return None
