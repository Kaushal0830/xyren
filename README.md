# Xyren NDR — CICIDS2017 Network Traffic Anomaly Detector

An end-to-end **hybrid AI network intrusion detection system (NDR/IDS)** built as a portfolio project for an AI Engineer role at a networking / security company.

- **Inline Detection Engine (`XGBoost`):** Sub-millisecond, deterministic multi-class flow classification (`BENIGN`, `DDoS`, `PortScan`, `BruteForce`) on CICIDS2017 tabular flow telemetry, with native **TreeSHAP** per-alert feature attribution.
- **Constrained Explanation Layer (`LLM`):** Asynchronous alert enrichment constrained to **explain and recommend only** in **strictly two lines** (*What happened* + *What the analyst should do*). It **never** makes or overrides the detection decision.
- **Async Email Attack Alerting (`SMTP`):** Sends structured incident emails (plain text + HTML) with per-class cooldown throttling against DDoS inbox storms, supporting real SMTP (Gmail/Outlook/SendGrid/etc.) plus a zero-config simulated dry-run mode.
- **SOC Replay Dashboard (`FastAPI` + `React`):** Replays held-out CICIDS2017 flows chronologically, displays live per-class counts and attack spikes, visually separates the XGBoost decision from the LLM explanation, supports one-click or automatic email alerting, and exposes full evaluation diagnostics (per-class P/R/F1, confusion matrix, and false-positive root-cause analysis).

---

## Architecture

```text
CICIDS2017 Flow CSVs (TrafficLabelling or MachineLearningCVE)
        │
        ▼
  ml/data_loader.py       ──► Strips whitespace/duplicate cols, removes Inf/NaN & negative
        │                     duration bugs, drops IPs/Ports/Timestamp from X, deduplicates
        │                     BEFORE splitting, performs within-class chronological (or stratified) split
        ▼
  ml/train.py             ──► Trains XGBoost with damped inverse-frequency class weights
        │                     + validation-set per-class threshold tuning (zero test leakage)
        │                     + TreeSHAP false-positive root-cause & operational cost analysis
        ▼
  artifacts/              ──► model.json, metadata.json, metrics.json,
        │                     false_positive_analysis.json, replay_flows.jsonl
        ▼
  FastAPI Backend         ──► /api/predict & /api/replay/batch  (XGBoost ONLY, <1 ms/flow)
        │                     /api/explain                     (LLM ONLY, async, strictly 2 lines)
        │                     /api/metrics                     (P/R/F1, CM, FP analysis)
        ▼
  React Dashboard         ──► Live chronological replay, alert feed, side-by-side separated
                              XGBoost Decision vs LLM Explanation panels, Model Diagnostics tab
```

---

## Repository Structure

```text
.
├── ml/
│   ├── schema.py                # Canonical 4-class taxonomy, CICIDS2017 feature list, leakage cols
│   ├── generate_sample_data.py  # Generates realistic CICIDS2017-schema CSV with authentic quirks
│   ├── data_loader.py           # CICIDS2017 cleaning, dedup, leakage prevention, time/stratified split
│   ├── inference_utils.py       # Shared thresholding + native TreeSHAP (zero train/serve skew)
│   └── train.py                 # XGBoost training, ablation, val threshold tuning, FP analysis
├── backend/
│   └── app/
│       ├── config.py            # Environment settings (OpenAI / Gemini / Anthropic / template fallback)
│       ├── schemas.py           # Strict Pydantic separation: DetectionResult vs AlertExplanation
│       ├── detector.py          # XGBoost booster + TreeSHAP serving engine
│       ├── explainer.py         # Constrained 2-line LLM explanation layer + caching + fallback
│       ├── replay.py            # Chronological held-out test flow replay store
│       └── main.py              # FastAPI server & endpoints
├── frontend/                    # React + TypeScript + Vite SOC traffic replay dashboard
├── artifacts/                   # Trained XGBoost model, metrics, FP analysis, replay stream
├── docs/
│   └── INTERVIEW_NOTES.md       # Deep-dive interview prep (XGBoost vs LLM, imbalance, FPs, flow physics)
├── tests/
│   └── test_pipeline_and_api.py # Automated unit & FastAPI integration tests
├── requirements.txt
└── .env.example
```

---

## Quick Start (End-to-End)

### 1. Create Python Environment & Install Dependencies

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Optional LLM & SMTP Email Alerting

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

- **Live LLM Explanations (optional):** Set **any one** of `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY` in `.env`. Without an API key, Xyren uses a clearly labeled deterministic telemetry-grounded template fallback (`source: "fallback_template"`).
- **Live Email Attack Alerts (optional):** Set `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, and `ALERT_EMAIL_TO` in `.env` (for Gmail, use `smtp.gmail.com:587` with a Google App Password). Without `SMTP_HOST`, Xyren operates in transparent `simulated_dry_run` mode so you can inspect full generated incident emails and test cooldown throttling in the UI without credentials.

### 3. Train the XGBoost Model (or Use Included Artifacts)

Trained artifacts are already included in `artifacts/`. To retrain from scratch:

**Option A — Immediate runnable mode (realistic CICIDS2017-schema sample dataset):**
```bash
python -m ml.train --generate-sample-if-missing
```

**Option B — Full Official UNB CICIDS2017 CSVs:**
1. Download the official [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) `TrafficLabelling` (recommended — includes timestamps for chronological splitting) or `MachineLearningCVE` CSVs (especially Tuesday `BruteForce`, Friday Afternoon `DDoS`, and Friday Afternoon `PortScan`).
2. Place the `.csv` files into `data/raw/` (remove `cicids2017_sample.csv` if present).
3. Run the exact same training script:
   ```bash
   python -m ml.train --data-dir data/raw --split-strategy auto
   ```
   *(Optional: pass `--max-rows-per-file 100000` for faster iteration on laptops.)*

### 4. Start the FastAPI Backend

Recommended (uses scoped hot-reload on `backend/` and `ml/` only, avoiding slow `.venv`/`node_modules` watching on Windows/OneDrive):

```powershell
# Windows (PowerShell — from repository root)
.\.venv\Scripts\python.exe run_backend.py

# Or directly via python -m uvicorn with scoped reload directories:
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --reload-dir backend --reload-dir ml --port 8000

# Fastest startup (single process, no reloader):
.\.venv\Scripts\python.exe run_backend.py --no-reload
```

```bash
# macOS / Linux / Git Bash
.venv/bin/python run_backend.py
# (On Git Bash on Windows: .venv/Scripts/python.exe run_backend.py)
```

Verify health at `http://127.0.0.1:8000/api/health` and interactive OpenAPI docs at `http://127.0.0.1:8000/docs`.

### 5. Start the React Traffic Replay Dashboard

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser:
1. Click **Play Replay** (or **Step**) to stream held-out CICIDS2017 flows chronologically through the live XGBoost detector.
2. Watch per-class counts (`BENIGN`, `DDoS`, `PortScan`, `BruteForce`), the live stacked traffic timeline, and the real-time alert feed.
3. Click any flagged alert to inspect the two strictly separated panels:
   - **Detection Engine Output (XGBoost):** predicted class, calibrated class probabilities, applied threshold, sub-ms latency, and top TreeSHAP feature drivers.
   - **LLM Alert Explanation Layer:** strictly two lines (*Line 1: What happened*, *Line 2: What the analyst should do*), constrained to explain & recommend only.
4. Switch to the **Model Diagnostics & FP Analysis** tab to inspect per-class Precision/Recall/F1/PR-AUC, the 4x4 confusion matrix, baseline vs balanced ablation, and false-positive operational cost analysis.

---

## Running Tests

```bash
pytest -v
```

---

## Included Baseline Evaluation Snapshot (Held-Out Test Set)

Trained on the bundled CICIDS2017-schema dataset (`24,600` raw rows -> `23,785` clean unique flows after removing `171` Inf/NaN rows, `48` negative-duration rows, `596` exact duplicates, `7` identifier/leakage columns, and `12` zero-variance columns; `within_class_chronological_70_15_15` split):

| Class | Precision | Recall | F1 | PR-AUC | Support | Tuned Threshold |
|---|---:|---:|---:|---:|---:|---:|
| **BENIGN** | 99.55% | 98.36% | 98.95% | 99.97% | 2,930 | — |
| **DDoS** | 95.86% | 95.15% | 95.51% | 99.60% | 268 | 0.80 |
| **PortScan** | 97.23% | 100.00% | 98.60% | 99.81% | 246 | 0.84 |
| **BruteForce** | 80.39% | 100.00% | 89.13% | 94.24% | 123 | 0.62 |

- **Macro-F1:** `95.55%` | **Macro PR-AUC:** `98.40%` | **Benign FPR:** `1.64%` (`48 / 2,930` benign flows flagged: `11` DDoS, `7` PortScan, `30` BruteForce).
- Notice how **ROC-AUC** on rare `BruteForce` is `99.83%` even though Precision is `80.39%` — a concrete demonstration of why **per-class Precision/Recall/F1 and PR-AUC** matter far more than accuracy or ROC-AUC under class imbalance.
- Full confusion matrix and TreeSHAP false-positive root-cause analysis are saved in `artifacts/metrics.json` and `artifacts/false_positive_analysis.json`, and visualized in the dashboard's **Model Diagnostics & FP Analysis** tab.

---

## Interview Preparation Notes

See [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) for concise, interview-ready answers covering:
1. Why XGBoost outperforms an LLM for tabular flow detection (latency, cost, determinism, interpretability, structured accuracy) and why a decoupled hybrid architecture is optimal.
2. Handling CICIDS2017 quirks (duplicate rows, Inf/NaN, identifier leakage, chronological vs. stratified splits).
3. Class imbalance handling (damped inverse-frequency weights + validation threshold tuning) and why accuracy is misleading.
4. False-positive root causes, operational costs, and reduction strategies.
5. Flow-level signatures of SYN floods, port scans, and brute-force attacks.
