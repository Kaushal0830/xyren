# Technical Interview Notes — AI Network Traffic Anomaly Detector

This document summarizes the ML design, systems architecture, and network-security domain fundamentals behind this project. It is structured around the questions most commonly asked in **AI Engineer / ML Systems** interviews at networking and cybersecurity companies (e.g., Cisco, Palo Alto Networks, Cloudflare, Arista, Juniper, Fortinet).

---

## 1. Why XGBoost for Flow Detection (and Why NOT an LLM)?

A common mistake in modern "AI security" prototypes is feeding raw telemetry directly into an LLM and asking *"Is this an attack?"*. In production network detection and response (NDR), **XGBoost (gradient-boosted decision trees) is strictly superior to an LLM for inline flow classification**, while an LLM excels asynchronously in the **alert explanation and SOC triage layer**.

| Dimension | XGBoost on Tabular Flow Features | LLM for Inline Detection |
|---|---|---|
| **Latency** | **0.2 – 1.0 ms** per flow on CPU (tens of thousands of flows/sec per core; <0.1 ms batched / Treelite / ONNX). | **300 – 2,000+ ms** per call — completely unusable inline at enterprise line rates (100k+ flows/sec). |
| **Cost** | Pennies per million flows on commodity CPU instances. | At 100k flows/sec (~8.6B flows/day), even \$0.15/1M tokens would cost **hundreds of thousands of dollars per day**. |
| **Determinism & Auditability** | **100% deterministic**: identical flow vector -> identical probability & exact TreeSHAP attribution. Critical for SOC audits and regression testing. | Stochastic sampling, silent model drift across API versions, and prompt sensitivity make compliance/regression testing brittle. |
| **Interpretability** | Exact local explanations via native **TreeSHAP** (`pred_contribs=True`) showing which numeric thresholds (e.g., `SYN Flag Count = 1`, `Bwd Packets = 0`) pushed the logit. | Post-hoc natural-language rationalizations are unfaithful and can hallucinate thresholds not actually used by the decision. |
| **Accuracy on Structured Data** | GBDTs remain state of the art on dense numerical tabular distributions with non-linear feature interactions, sharp thresholds, and skewed heavy-tailed scales (microseconds to gigabits/sec). | Tokenizing 70+ floating-point telemetry features destroys numeric precision and wastes context capacity; LLMs struggle with calibrated multi-class probabilities on tabular data. |
| **Security & Attack Surface** | Immune to prompt injection; operates purely on validated numeric feature vectors. | Vulnerable to prompt injection if packet headers, DNS names, or HTTP User-Agents are interpolated into detection prompts. |

### The Right AI System Design: Decoupled Hybrid Architecture

```
NetFlow / IPFIX / CICFlowMeter
         │  (100% of flows, <1 ms)
         ▼
┌──────────────────────────────┐
│  XGBoost Detection Engine    │  <-- Owns 100% of the classification decision
│  + Val-Tuned Thresholds      │      Deterministic, calibrated, TreeSHAP drivers
│  + Native TreeSHAP           │
└──────────────┬───────────────┘
               │
               ├── BENIGN (~80-99% of flows) ──► Pass / Metrics Only (Zero LLM calls!)
               │
               └── ATTACK ALERT (~1-20% of flows, async)
                        ▼
               ┌──────────────────────────────┐
               │  Constrained LLM Explainer   │  <-- Explain & recommend ONLY
               │  Input: class + SHAP + stats │      Never re-classifies or overrides
               │  Output: strictly 2 lines    │      Cached + graceful fallback
               └──────────────────────────────┘
```

**Key interview talking point:** Because benign traffic is never sent to the LLM and alerts are enriched **asynchronously**, the high-throughput detection path never stalls on external LLM latency or outages.

---

## 2. CICIDS2017 Data Hygiene & Leakage Prevention

Blindly loading CICIDS2017 CSVs and calling `train_test_split` routinely yields a **fake 99.9% F1** that collapses in production. Our pipeline (`ml/data_loader.py`) explicitly fixes five documented CICIDS2017 failure modes:

1. **Header whitespace & duplicate columns:** CICFlowMeter emits leading spaces (`' Destination Port'`, `' Label'`) and a duplicate column (`'Fwd Header Length.1'`), plus `latin-1`/`cp1252` characters (en-dash in `Web Attack – Brute Force`). We strip headers, handle encoding fallbacks, and drop duplicate columns.
2. **Infinite & NaN rate features:** Zero-duration flows (`Flow Duration == 0`) produce `Infinity` and `NaN` in `Flow Bytes/s` and `Flow Packets/s`. CICFlowMeter also has a known timestamp-wrap bug emitting negative `Flow Duration` values. We replace `±inf` with `NaN`, filter invalid rows, and audit exact counts dropped.
3. **Identifier / shortcut leakage:** In CICIDS2017's lab topology, a single attacker host (`172.16.0.1`) targets fixed victim servers on fixed ports (`80` for DDoS, `22` for SSH-Patator). Keeping `Flow ID`, `Source/Destination IP`, `Source/Destination Port`, or `Timestamp` lets XGBoost memorize testbed IPs and ports instead of learning network behavior. We **strip all identifier columns from `X`** and keep them strictly in a separate metadata struct for replay visualization and chronological splitting.
4. **Exact duplicate flow rows:** CICIDS2017 contains tens of thousands of identical flow rows (especially in PortScan and Benign). Deduplicating **before** splitting prevents the exact same feature vector from appearing in both train and test.
5. **Honest splitting (time-aware vs. stratified):**
   - When `Timestamp` is present (`TrafficLabelling` CSVs), we use a **within-class chronological split (70/15/15)** — early flows in train, middle in validation, late flows in test. *Why within-class instead of naive global chronological?* In official CICIDS2017, attacks happen on distinct days (BruteForce on Tuesday, DDoS/PortScan on Friday afternoon), so a naive global time split puts 100% of Friday attacks into test and 0% into train. Within-class chronological splitting prevents future-to-past temporal leakage inside every campaign while keeping all classes in all splits.
   - When `Timestamp` is absent (`MachineLearningCVE` CSVs), we use a **stratified 70/15/15 split after deduplication**.
   - Zero-variance features (`Bwd PSH Flags`, `Fwd/Bwd Avg Bulk*`, etc.) are detected **strictly on `X_train`** so test statistics never leak into preprocessing.

---

## 3. Class Imbalance & Why Accuracy Is Misleading

### Why Accuracy Fails in Network Security
In real enterprise networks, **95% – 99.9%+ of flows are benign** (and ~80%+ in CICIDS2017). A trivial dummy classifier that predicts `BENIGN` for every flow achieves:
- **98% Accuracy** (on a 98/2 split)
- **0% Recall** on DDoS, PortScan, and BruteForce — missing every single intrusion.

Therefore, we evaluate using:
- **Per-class Precision, Recall, and F1** (especially on minority classes like `BruteForce`)
- **Macro-F1** (weights every attack class equally regardless of support)
- **Per-class PR-AUC (Average Precision)** — far more informative than ROC-AUC under severe class imbalance, because ROC-AUC stays artificially high (~0.99) even when Precision collapses due to huge numbers of True Negatives (`FPR = FP / (FP + TN)` stays tiny when `TN` is massive).
- **Benign False Positive Rate (FPR)** — directly measures SOC alert noise.

### How We Handled Class Imbalance
We combined **two complementary levers** (and avoided naive SMOTE):

1. **Damped inverse-frequency sample weights during training:**
   $$w_c \propto \left(\frac{N}{K \cdot N_c}\right)^{\alpha}, \quad \alpha = 0.75$$
   Full inverse weighting ($\alpha = 1.0$) can over-penalize rare-class misses so aggressively that the model floods the SOC with false positives. Dampening ($\alpha = 0.75$) lifts minority-class recall cleanly while preserving probability calibration.
2. **Validation-set per-class threshold tuning (never tuned on test!):**
   Instead of symmetric `argmax(p)`, each attack class $c \in \{\text{DDoS}, \text{PortScan}, \text{BruteForce}\}$ gets its own threshold $\tau_c$ tuned via coordinate ascent on `X_val` to maximize Macro-F1 subject to a benign FPR budget (e.g., $\le 2.5\%$). At inference time, an attack class triggers if $p_c \ge \tau_c$ (selecting the class with the largest relative margin $p_c / \tau_c$). This also gives SOC operators an operational knob to tighten/loosen alerting per attack class without retraining.

*Why not SMOTE?* Linear interpolation between two tabular network flows frequently creates **physically impossible synthetic packets/flows** (e.g., fractional `SYN Flag Count = 0.43`, or `Total Fwd Packets * Fwd Packet Length Mean != Total Length of Fwd Packets`). Sample weighting + threshold tuning preserves real TCP/IP invariants.

---

## 4. False Positives: Root Causes, Operational Cost, and Reduction

False positives are the #1 reason ML-based IDS systems get disabled in real SOCs. Our training pipeline automatically runs TreeSHAP over every Benign flow misclassified as an attack (`artifacts/false_positive_analysis.json`) and compares FP feature medians against true Benign and true Attack distributions.

| False Positive Type | Typical Benign Root Cause | Operational Cost | How to Reduce |
|---|---|---|---|
| **BENIGN -> DDoS** | Bursty CDN downloads, software updates, unidirectional telemetry shippers, or asymmetric routing / upstream packet loss causing forward bursts with few backward ACKs. | **HIGH:** Automated DDoS mitigations (rate-limiting, WAF challenge, BGP blackholing) can cause **self-inflicted outages** for high-value customers or egress proxies, plus on-call SRE pages. | Require **volumetric multi-flow aggregation** per destination VIP over a 10s window before auto-mitigating; raise DDoS threshold on known egress paths; downstream allowlist for CDN/backup peers. |
| **BENIGN -> PortScan** | Load-balancer / Kubernetes TCP health probes, Nagios/Prometheus checks, or clients hitting a recently restarted service (1–2 packets, zero payload, immediate `RST`/`FIN`). | **MEDIUM:** High alert volume drives **SOC alert fatigue**; automated NAC/firewall quarantine can knock out infrastructure monitoring hosts or corporate NAT gateways. | Pair per-flow scoring with **host-level fan-out windowing** (count distinct destination ports per source IP over 60s — 1 closed port is noise, 30+ ports is a scan); CMDB-synced scanner allowlist in SOAR. |
| **BENIGN -> BruteForce** | Misconfigured CI/CD runners or cron jobs retrying SSH/SFTP with an expired key; automated service polling with uniform bidirectional packet sizes and regular IAT. | **MEDIUM-HIGH:** Automated IP bans or account lockouts can break **production deploy pipelines / ETL jobs**; manual triage costs 5–15 min per ticket correlating against `sshd`/IAM logs. | Correlate flow alerts with **auth failure logs** (PAM / IdP) or require repeated bursts from the same source within 2 minutes; use higher thresholds for internal CI subnets than internet bastions. |

**Key design principle:** Never hardcode allowlisted IPs *inside* the ML classifier — keep allowlists, CMDB context, and windowed correlation in the **post-model policy/SOAR layer** so the ML model stays portable across customer networks.

---

## 5. Network Domain Depth: How Attacks Appear in Flow Data

Flow telemetry (NetFlow / IPFIX / CICFlowMeter) summarizes bidirectional packet sequences between a 5-tuple without inspecting encrypted payloads — which is why flow-based detection remains effective even under **TLS 1.3 and QUIC**.

### A. SYN Flood (DDoS)
In a TCP SYN flood, the attacker sends high-volume TCP `SYN` packets (often with spoofed source IPs) and intentionally **never completes the 3-way handshake (`ACK`)**, exhausting the target's half-open SYN backlog queue.

- **Flow-level signature:**
  - **TCP flags:** `SYN Flag Count >= 1`, `ACK Flag Count == 0` (or very low), `PSH == 0`, `FIN == 0`.
  - **Extreme directional asymmetry:** Many `Total Fwd Packets` (or many distinct single-packet flows) with **0 or 1 `Total Backward Packets`** (`Down/Up Ratio` near `0`).
  - **Minimal payload:** `Fwd Packet Length Mean` is tiny (TCP/IP header only, ~0 payload bytes in CICFlowMeter) with near-zero `Fwd Packet Length Std`.
  - **High rate / tight timing:** Elevated `Flow Packets/s` and `Fwd Packets/s`, very short `Flow IAT Mean` with low jitter.
- **Volumetric HTTP/LOIC DDoS variant:** High `Flow Packets/s`, repetitive small uniform forward requests (`Fwd Packet Length Std` low), and degraded/starved server responses (`Down/Up Ratio` drops as the server saturates).

### B. Port Scan (Reconnaissance — e.g., Nmap SYN / Connect Scan)
An attacker probes many destination ports on a target host/subnet to map open services before exploitation.

- **Flow-level signature (per individual flow):**
  - **Ultra-short duration:** `Flow Duration` is microseconds to a few milliseconds (single probe + immediate `RST` from closed ports or `SYN-ACK` followed by `RST` in a stealth SYN scan).
  - **Tiny packet counts:** `Total Fwd Packets` = 1–2, `Total Backward Packets` = 0–1.
  - **Little or no payload:** `Total Length of Fwd Packets` and `Total Length of Bwd Packets` near `0`, `act_data_pkt_fwd == 0`, very small `Average Packet Size`.
  - **Flag pattern:** Elevated `SYN Flag Count` and/or `RST Flag Count` (closed ports reply with `RST-ACK`), zero `PSH` flags.
- **Cross-flow / host-level signature (critical production nuance!):**
  A single flow with 1 SYN and 1 RST is ambiguous (could be a health check or restarted service). What makes a port scan unmistakable at the network level is **one source IP contacting dozens or thousands of distinct destination ports across a short window with minimal payload per flow**. Mentioning both the *per-flow* features our XGBoost model uses AND the *windowed host-level fan-out* aggregation you would add in production (e.g., via Flink / eBPF / streaming windowing) shows strong systems maturity.

### C. Brute Force (e.g., SSH-Patator / FTP-Patator)
Automated tools repeatedly open authentication sessions and try username/password pairs from a wordlist.

- **Flow-level signature:**
  - **Full bidirectional TCP handshakes:** Unlike SYN floods or port scans, brute force completes TCP handshakes and exchanges auth banners/challenges: `PSH == 1`, `ACK == 1`, often `SYN` + `FIN`.
  - **Balanced packet exchange:** `Total Fwd Packets` and `Total Backward Packets` are both moderate (roughly 8–25 packets), giving a balanced `Down/Up Ratio` near `0.8 – 1.3`.
  - **Consistent small-to-medium payload sizes:** Repeated auth negotiations produce tightly clustered `Fwd/Bwd Packet Length Mean` (~70–240 bytes) — larger than port scans, smaller and more uniform than bulk HTTPS downloads.
  - **Machine-like cadence:** Lower `Flow IAT Std` (less human think-time jitter) than interactive SSH terminal sessions.

---

## 6. Likely Follow-Up Questions in an AI Engineer Interview

- **Q: How would you deploy this at 100 Gbps / 1M flows per second?**
  Export flows via IPFIX/NetFlow or eBPF (`XDP`/`tc`) -> Kafka -> Flink/Rust streaming feature aggregator (computing both per-flow and 60s host-window features) -> compile XGBoost via **Treelite / ONNX Runtime** in a stateless C++/Rust/Go scoring microservice (<0.1 ms/flow) -> publish only flagged alerts to an alert topic -> async Python/FastAPI worker enriches alerts with the constrained LLM (rate-limited + cached) and writes to SIEM/SOAR.
- **Q: How do you handle concept drift as network traffic evolves?**
  Monitor input feature distribution drift (PSI / KS-test on key features like `Flow Packets/s`, `Down/Up Ratio`), monitor alert volume & prediction entropy per class, collect SOC analyst disposition labels (`True Positive` / `Benign FP`) as an active-learning feedback loop, and run scheduled rolling-window retraining with shadow deployment before promoting new model weights.
- **Q: How do you prevent the LLM explanation layer from hallucinating or being prompt-injected?**
  (1) Pass **only sanitized numeric flow statistics and TreeSHAP values** — never raw HTTP headers, DNS hostnames, or packet payloads. (2) Enforce a strict two-line output parser (`parse_strict_two_lines`) with graceful deterministic fallback. (3) Keep the detection decision completely immutable upstream of the LLM in both the API contract (`DetectionResult` vs `AlertExplanation`) and the UI.
