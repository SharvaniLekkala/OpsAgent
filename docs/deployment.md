# Deployment Guide (`docs/deployment.md`)

## Option 1: Local Development with Ollama (Recommended Zero-Cost Setup)

1. Install Ollama and verify models:
   ```bash
   ollama list
   ollama pull qwen2.5:3b
   ```
2. Install Python dependencies and configure `.env`:
   ```bash
   cp .env.example .env
   pip install -r requirements.txt
   ```
   Key defaults in `.env`:
   ```env
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=qwen2.5:3b
   OLLAMA_BASE_URL=http://localhost:11434
   PII_POLICY=mask
   PII_MASK_EXTERNAL_ONLY=true
   ```
3. Generate synthetic building data:
   ```bash
   python data/generate.py --db-path data/building.duckdb --gt-path evals/ground_truth.json --days 14 --seed 42
   ```
4. Run FastAPI backend:
   ```bash
   PYTHONPATH=src uvicorn opsagent.api:app --reload --port 8000
   ```
5. Run React frontend (separate terminal):
   ```bash
   cd frontend
   npm ci
   npm run dev
   ```

## Option 2: Optional Google Gemini Setup

Set in `.env` (no extra paid SDK required — uses REST API directly):
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.0-flash
```
PII is automatically masked before outbound calls to `gemini` or `openai`.

## Option 3: Docker Compose

```bash
cp .env.example .env
docker compose up --build
```
Optional profiles:
- Local Ollama container: `docker compose --profile ollama up --build`
- Prometheus scraper (`http://localhost:9090`): `docker compose --profile monitoring up --build`

Endpoints:
- Frontend UI: `http://localhost:3000`
- FastAPI Docs: `http://localhost:8000/docs`
- Readiness probe: `http://localhost:8000/v1/health/ready`
- Prometheus metrics: `http://localhost:8000/metrics`

## Production Checklist

1. Replace default `OPSAGENT_APPROVAL_SECRET` with a long random string and set `OPSAGENT_REQUIRE_SECRET=true`.
2. Set distinct `OPSAGENT_EMPLOYEE_KEY`, `OPSAGENT_MANAGER_KEY`, and `OPSAGENT_ADMIN_KEY`.
3. Restrict `OPSAGENT_CORS_ORIGINS` to your deployed frontend origin(s).
4. Place TLS termination in front of nginx/uvicorn.
5. Note: in-memory `METRICS` reset on container restart unless scraped by Prometheus.
