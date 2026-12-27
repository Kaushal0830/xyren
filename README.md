# Xyren NDR — AI Network Traffic Anomaly Detector

**Live Demo:** https://xyren-ndr-production.up.railway.app  
**API Docs (Swagger):** https://xyren-ndr-production.up.railway.app/docs  
**Health Check:** https://xyren-ndr-production.up.railway.app/api/health

An end-to-end **hybrid Network Detection & Response (NDR)** portfolio project engineered for AI Engineer roles in networking and cybersecurity. **Xyren NDR** pairs a deterministic, sub-millisecond **XGBoost** classifier for inline flow-level intrusion detection with a **strictly constrained LLM advisor** for asynchronous SOC alert triage, wrapped in a mobile-responsive **FastAPI + React** security operations console.

---

## Key Capabilities

- **Inline Detection Engine (`XGBoost` + `TreeSHAP`):** Multi-class tabular classification across `BENIGN`, `DDoS`, `PortScan`, and `BruteForce` on 64 behavioral CICIDS2017 flow features (works on encrypted TLS 1.3 / QUIC traffic because payloads are never required), with native exact **TreeSHAP** (`pred_contribs=True`) per-alert attribution.
- **Constrained SOC Triage Advisor (`LLM`):** Runs asynchronously **only on flagged attacks** (benign traffic incurs zero LLM cost). Constrained by prompt, Pydantic schema (`role="explain_and_recommend_only"`), numeric-only input isolation, and a strict two-line parser to return:
  1. **What happened** (grounded in flow features & TreeSHAP drivers)
  2. **Recommended analyst action** (concrete SOC triage/mitigation next step)
  Supports **OpenAI**, **Google Gemini**, and **Anthropic** via `.env`, with a transparent deterministic telemetry-grounded fallback.
- **Multi-Stream Traffic Replay (5 Scenarios + Live Shuffle):** Switch live between `Held-Out Mixed`, `DDoS / SYN Flood Wave`, `PortScan Recon Sweep`, `SSH / FTP BruteForce Campaign`, and `Live Randomized Stream` (reshuffleable on demand) — all drawn from unseen held-out test flows.
- **Live Raw CICIDS2017 CSV Upload & Cleaning:** Upload or paste any raw CICIDS2017-formatted CSV (labeled or unlabeled) in the UI; Xyren cleans header whitespace, duplicate `Fwd Header Length.1`, `Inf`/`NaN`, negative-duration bugs, and exact duplicates live, strips IPs/ports/timestamps from the ML vector, displays a cleaning audit, and streams it immediately.
- **Interactive `Flow Probe` (What-If Lab):** Load realistic attack/benign presets (SYN Flood, Nmap SYN/RST Probe, SSH-Patator Loop, Normal HTTPS, K8s TCP Health Check), edit TCP flags, packet counts, packet sizes, duration, or raw 64-feature JSON, and inspect live XGBoost probability, threshold, TreeSHAP, and 2-line advisor changes.
- **Anti-Storm Email Attack Alerting:** Dispatches structured plain-text + HTML incident emails asynchronously via **Resend HTTPS API** (works on Railway Free/Trial/Hobby) or direct **SMTP**, protected by a **60-second per-attack-class cooldown**, minimum confidence floor, optional **locked recipient mode** (`ALERT_EMAIL_LOCK_RECIPIENT`), and zero-config `DRY-RUN` preview mode.
- **Model Diagnostics & False-Positive Cost Analysis:** Displays baseline vs. balanced ablation, per-class Precision/Recall/F1/PR-AUC/Threshold table, 4×4 confusion matrix heatmap, TreeSHAP false-positive root-cause & operational cost breakdown, top global gain features, and CICIDS2017 cleaning audit.

---

## Architecture

```text
CICIDS2017 Flow CSVs (Official UNB TrafficLabelling / MachineLearningCVE or Sample Generator)
        │
        ▼
  ml/data_loader.py       ──► Strips header whitespace & duplicate Fwd Header Length.1,
        │                     removes Inf/NaN & negative-duration bugs, drops leakage cols
        │                     (IPs, Ports, Flow ID, Timestamp, Protocol) from X,
        │                     deduplicates BEFORE splitting, within-class chronological split
        ▼
  ml/train.py             ──► Trains unweighted baseline + balanced XGBoost (alpha=0.75)
        │                     + validation-set per-class threshold tuning (zero test leakage)
        │                     + TreeSHAP false-positive root-cause & operational cost analysis
        ▼
  artifacts/              ──► model.json · metadata.json · metrics.json
        │                     false_positive_analysis.json · replay_flows.jsonl (600 test flows)
        ▼
  FastAPI Backend         ──► /api/predict & /api/replay/batch   (XGBoost ONLY, zero LLM)
  (backend/app/)          ──► /api/explain                       (Async LLM ONLY, strictly 2 lines)
                          ──► /api/analyze                       (Detection + Advisor separated)
                          ──► /api/ingest/csv                    (Live raw CICIDS2017 cleaning)
                          ──► /api/alerts/email/send             (Async Resend HTTPS / SMTP + cooldown)
        ▼
  React + TS Console      ──► Traffic Monitor · Flow Probe Lab · Model Diagnostics
  (Mobile-Responsive)         Strictly separated Detection Verdict vs SOC Triage Advisor
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **ML & Data** | Python 3.11, XGBoost (`multi:softprob`, `hist`, native TreeSHAP), scikit-learn, Pandas, NumPy |
| **Backend API** | FastAPI, Pydantic v2, pydantic-settings, Uvicorn (`watchfiles`), httpx, stdlib `smtplib` |
| **Frontend** | React 18, TypeScript (strict), Vite 6, Lucide React, custom obsidian/graphite responsive CSS |
| **Testing & Deploy** | pytest, multi-stage Docker (`Dockerfile`, `Dockerfile.backend`, `Dockerfile.frontend`), Docker Compose, Railway, Render, Vercel |

---

## Repository Structure

```text
.
├── ml/
│   ├── schema.py                    # 4-class taxonomy, label map, leakage cols, 76 CICIDS features
│   ├── generate_sample_data.py      # Realistic CICIDS2017-schema CSV generator with authentic quirks
│   ├── data_loader.py               # Quirk cleaning, dedup, leakage removal, chronological/stratified split
│   ├── inference_utils.py           # Shared thresholding + native TreeSHAP (zero train/serve skew)
│   └── train.py                     # Baseline vs balanced XGBoost, val tuning, FP analysis, artifact export
├── backend/
│   └── app/
│       ├── config.py                # Environment settings (LLM, Resend HTTPS, SMTP, CORS, cooldown)
│       ├── schemas.py               # Strict Pydantic separation: DetectionResult vs AlertExplanation
│       ├── detector.py              # TrafficDetector: XGBoost booster + TreeSHAP serving engine
│       ├── explainer.py             # AlertExplainer: constrained 2-line LLM + SHA-256 cache + fallback
│       ├── notifier.py              # EmailAlertNotifier: async Resend/SMTP + cooldown + dry-run
│       ├── replay.py                # ReplayStore: 5 built-in scenarios + live raw CSV ingestion
│       └── main.py                  # FastAPI server, lifespan hook, CORS, SPA serving, REST routes
├── frontend/
│   └── src/
│       ├── App.tsx                  # Root SOC console, multi-stream replay, CSV & Email drawers
│       ├── api.ts / types.ts        # Typed API client & TypeScript contracts
│       ├── index.css                # Mobile-responsive obsidian/graphite SOC design system
│       └── components/
│           ├── TimelineChart.tsx    # Stacked SVG telemetry timeline + interactive hover tooltip
│           ├── AlertInspector.tsx   # Separated Detection Verdict (XGBoost) & SOC Triage Advisor
│           ├── FlowProbeLab.tsx     # Interactive What-If flow tester & raw 64-feature JSON probe
│           └── ModelDiagnostics.tsx # Per-class metrics, CM heatmap, FP cost cards, Gain chart, Audit
├── artifacts/                       # Committed trained model, metrics, FP analysis, 600 replay flows
├── docs/
│   ├── INTERVIEW_NOTES.md           # Deep-dive interview guide (XGBoost vs LLM, imbalance, FPs, flow physics)
│   └── DEPLOYMENT.md                # Railway, Render, Vercel, Docker Compose, Cloud Run guide
├── tests/
│   └── test_pipeline_and_api.py     # 6 automated unit & FastAPI integration tests
├── Dockerfile                       # Unified full-stack multi-stage container (used by Railway)
├── Dockerfile.backend               # Backend-only production container
├── Dockerfile.frontend              # Frontend-only Nginx container
├── docker-compose.yml               # Local/VPS full-stack Docker Compose
├── render.yaml                      # Render Blueprint
├── run_backend.py                   # Windows/OneDrive-safe Uvicorn launcher (scoped reload dirs)
├── requirements.txt
└── .env.example
```

---

## REST API Surface

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Model version, feature count, thresholds, LLM mode, email mode, replay count |
| `GET` | `/api/metrics` | Held-out test metrics, baseline ablation, confusion matrix, FP analysis, cleaning audit |
| `POST` | `/api/predict` | XGBoost-only classification + TreeSHAP drivers (zero LLM involvement) |
| `POST` | `/api/explain` | Constrained two-line LLM explanation only (`explain_and_recommend_only`) |
| `POST` | `/api/analyze` | Runs XGBoost first, then conditionally calls advisor; returns separated objects |
| `GET` | `/api/replay/streams` | Lists built-in traffic scenarios + any uploaded custom CSV stream |
| `POST` | `/api/replay/shuffle` | Generates a fresh randomized ordering for `randomized_live` |
| `GET` | `/api/replay/batch` | Scores a batch of flows live (`?stream=heldout_mixed&offset=0&limit=8`) |
| `POST` | `/api/ingest/csv` | Cleans & loads a raw CICIDS2017 CSV into stream `uploaded_csv` |
| `GET` | `/api/ingest/sample-csv` | Downloads a quirked raw CICIDS2017 sample CSV for live upload demos |
| `GET` | `/api/alerts/email/status` | Email delivery mode (`resend_api` / `smtp_live` / `simulated_dry_run`), lock status & history |
| `POST` | `/api/alerts/email/send` | Dispatches an attack alert email (with per-class cooldown & `force` manual override) |

---

## Quick Start (Local Development)

### 1. Python Environment
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional `.env` Configuration
```bash
cp .env.example .env
```
- **Live LLM Explanations (optional):** Set `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY`. Without a key, Xyren runs a clearly labeled deterministic telemetry-grounded fallback (`source: "fallback_template"`).
- **Live Email Alerts (optional):** Set `RESEND_API_KEY` + `ALERT_EMAIL_TO` (recommended for cloud platforms like Railway Free/Hobby where outbound SMTP ports are blocked) **or** configure `SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD`. Without credentials, Xyren operates in safe `DRY-RUN` preview mode.

### 3. Train Model (Optional — Artifacts Included)
Pre-trained artifacts are already committed in `artifacts/`. To retrain from scratch:

```bash
# Option A: Bundled realistic CICIDS2017-schema generator
python -m ml.train --generate-sample-if-missing

# Option B: Official UNB CICIDS2017 CSVs (place TrafficLabelling or MachineLearningCVE CSVs in data/raw/)
python -m ml.train --data-dir data/raw --split-strategy auto
```

### 4. Run Backend & Frontend
Terminal 1 — FastAPI backend (scoped hot-reload on `backend/` and `ml/` only):
```powershell
.\.venv\Scripts\python.exe run_backend.py
# Fastest startup (single process, no reloader):
.\.venv\Scripts\python.exe run_backend.py --no-reload
```
Terminal 2 — React + Vite dashboard:
```bash
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** and click **Start Replay**, switch scenarios, upload a raw CSV, or test custom flows in **Flow Probe**.

### 5. Run Automated Tests
```bash
pytest -v
```

---

## Held-Out Evaluation Snapshot

> **Dataset Transparency:** Committed artifacts (`artifacts/metadata.json`) were trained on `cicids2017_schema_sample` (`24,600` synthetic CICIDS2017-schema flows with injected CICFlowMeter quirks and overlapping benign edge cases). The exact same `ml/data_loader.py` and `ml/train.py` pipeline runs unchanged on official UNB CICIDS2017 CSVs.

- **Data Hygiene:** `24,600` raw rows → `23,785` clean unique flows (`171` Inf/NaN, `48` negative-duration, `596` exact duplicates removed before splitting; `7` leakage columns, `1` duplicate column, `12` zero-variance columns dropped; `within_class_chronological_70_15_15` split).

| Class | Precision | Recall | F1 | PR-AUC | ROC-AUC | Support | Tuned Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BENIGN** | 99.55% | 98.36% | 98.95% | 99.97% | 99.83% | 2,930 | — |
| **DDoS** | 95.86% | 95.15% | 95.51% | 99.60% | 99.97% | 268 | 0.80 |
| **PortScan** | 97.23% | 100.00% | 98.60% | 99.81% | 99.99% | 246 | 0.84 |
| **BruteForce** | 80.39% | 100.00% | 89.13% | 94.24% | 99.83% | 123 | 0.62 |

- **Macro-F1:** `95.55%` (unweighted baseline `96.35%`; balanced weights lifted rare `BruteForce` recall from `98.37%` → **`100.00%`** and cut DDoS FPs from `13` → `11`).
- **Benign False Positives:** `48 / 2,930` (`1.64%` FPR: `11` DDoS, `7` PortScan, `30` BruteForce). Notice `BruteForce` ROC-AUC is `99.83%` even though Precision is `80.39%` — demonstrating why **per-class Precision/Recall/F1 and PR-AUC** matter far more than Accuracy or ROC-AUC under class imbalance.

---

## Documentation & Interview Prep

- **Technical Interview Notes:** [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) — XGBoost vs. LLM tradeoffs, CICIDS2017 leakage prevention, class imbalance math, false-positive operational costs, and flow-level signatures of SYN floods, port scans, and brute force.
- **Deployment Guide:** [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Railway, Render + Vercel, Docker Compose, and Cloud Run setup.
