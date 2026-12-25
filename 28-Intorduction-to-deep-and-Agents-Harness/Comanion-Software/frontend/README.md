# Companion CRM Frontend

Single-Page Proactive AI Command Center for Small B2B Agencies built with **React 19**, **TypeScript**, **Vite**, and **Tailwind CSS v4**.

- **Frontend PRD:** [`../frontend-prd.md`](../frontend-prd.md)
- **Backend OpenAPI Contract:** [`../backend/openapi.json`](../backend/openapi.json)

## Quickstart

### 1. Start the Backend (Terminal 1)
```bash
.venv/bin/uvicorn app.main:app \
  --app-dir 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend \
  --reload --port 8000
```

### 2. Start the Frontend (Terminal 2)
```bash
cd 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite automatically proxies `/api/*` and `/health` to `http://127.0.0.1:8000`.

### 3. Production Build & Type Check
```bash
npm run build
```
