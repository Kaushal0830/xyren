# Deployment Guide — NetGuard AI

Everything needed to deploy this project is saved in the repository. Because the trained XGBoost model and held-out replay stream (`artifacts/*`, ~3.1 MB total) are committed alongside the code, you can deploy without running training in the cloud.

---

## 0. Push to GitHub First

Verify `.env` is **not** committed (`.gitignore` already excludes `.env`, `.venv/`, `frontend/node_modules/`, and `data/raw/*.csv`), while `artifacts/` **is** included:

```powershell
git init
git add .
git status   # Confirm .env and data/raw/*.csv are NOT listed, and artifacts/* ARE listed
git commit -m "Initial commit: CICIDS2017 XGBoost + LLM network anomaly detector"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

---

## Option A — Recommended Free Portfolio Deployment (Render + Vercel)

### 1. Deploy the FastAPI + XGBoost Backend on Render
1. Go to [render.com](https://render.com) -> **New +** -> **Blueprint** (or **Web Service** using `Dockerfile.backend`).
2. Connect your GitHub repository — Render automatically reads [render.yaml](../render.yaml) and [Dockerfile.backend](../Dockerfile.backend).
3. In Render's **Environment** tab, configure:
   - `LLM_PROVIDER=auto`
   - *(Optional, for live LLM explanations)* set **one** of:
     - `OPENAI_API_KEY` (default model `gpt-4o-mini`)
     - `GEMINI_API_KEY` (default model `gemini-2.5-flash`)
     - `ANTHROPIC_API_KEY` (default model `claude-3-5-haiku-latest`)
   - Leave `CORS_ORIGINS` as default for now — you'll add your Vercel URL in step 3.
4. Once live, note your backend URL (e.g., `https://netguard-ai-backend.onrender.com`) and verify `https://<backend-url>/api/health` returns `{"status":"ok", ...}`.

### 2. Deploy the React Dashboard on Vercel
1. Go to [vercel.com](https://vercel.com) -> **Add New Project** -> import your GitHub repository.
2. Set **Root Directory** to `frontend` (Vercel automatically reads [frontend/vercel.json](../frontend/vercel.json)).
3. Add one Environment Variable:
   - `VITE_API_URL` = `https://netguard-ai-backend.onrender.com` *(no trailing slash)*
4. Click **Deploy** and note your live frontend URL (e.g., `https://netguard-ai.vercel.app`).

### 3. Lock Down CORS on Render
Back in Render -> **Environment**, update:
```text
CORS_ORIGINS=https://netguard-ai.vercel.app,http://localhost:5173
```
Save changes (Render auto-restarts) and open your Vercel URL to run live traffic replay.

---

## Option B — Single-Command Docker Compose (VPS / EC2 / Local Docker)

Requires Docker Desktop or Docker Engine + Compose plugin.

1. *(Optional)* Create `.env` from `.env.example` and add your LLM API key.
2. Build and start both containers:
   ```bash
   docker compose up --build -d
   ```
3. Open **`http://localhost:8080`** (Nginx serves the React app and proxies `/api/*` directly to the `backend:8000` container).
4. Stop with:
   ```bash
   docker compose down
   ```

---

## Option C — Railway / Fly.io / Google Cloud Run (Backend)

`Dockerfile.backend` automatically reads the `$PORT` environment variable (`--port ${PORT:-8000}`), runs as a non-root user, installs `libgomp1` for XGBoost, and exposes `/api/health` for health checks:

- **Railway:** Connect GitHub repo -> select `Dockerfile.backend` -> set `CORS_ORIGINS` and optional LLM key.
- **Google Cloud Run:**
  ```bash
  gcloud run deploy netguard-backend \
    --source . \
    --region us-central1 \
    --allow-unauthenticated \
    --memory 1Gi \
    --set-env-vars "LLM_PROVIDER=auto,CORS_ORIGINS=https://<your-frontend-domain>"
  ```
  *(Note: Cloud Run uses `Dockerfile` by default, so pass `--dockerfile Dockerfile.backend` or copy `Dockerfile.backend` to `Dockerfile`.)*

---

## Environment Variable Reference

| Variable | Where | Required | Default | Purpose |
|---|---|---|---|---|
| `VITE_API_URL` | Frontend (Vercel/build) | Only when split-hosted | `""` (relative `/api`) | Backend base URL for React fetch calls |
| `CORS_ORIGINS` | Backend | Yes in prod | `http://localhost:5173,...` | Comma-separated allowed frontend origins |
| `LLM_PROVIDER` | Backend | No | `auto` | `auto`, `openai`, `gemini`, `anthropic`, or `template` |
| `OPENAI_API_KEY` | Backend | Optional | `""` | Enables live OpenAI explanations (`gpt-4o-mini`) |
| `GEMINI_API_KEY` | Backend | Optional | `""` | Enables live Gemini explanations (`gemini-2.5-flash`) |
| `ANTHROPIC_API_KEY` | Backend | Optional | `""` | Enables live Anthropic explanations (`claude-3-5-haiku-latest`) |
| `LLM_TIMEOUT_SECONDS` | Backend | No | `12` | Timeout before falling back to template explainer |
| `PORT` | Backend container | No | `8000` | Injected automatically by Render / Railway / Cloud Run |
