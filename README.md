# AuditPulse AI

> Production-ready AI-powered automated code audit, policy enforcement, and compliance verification platform.

---

## 🏛️ Monorepo Architecture

```
AuditPulse AI/
├── backend/
│   ├── .venv/                      # Isolated Python 3.14 virtual environment
│   ├── app/
│   │   ├── main.py                 # FastAPI application entrypoint with /health
│   │   ├── agent/                  # Multi-agent LangGraph orchestrators & tools
│   │   └── rag/                    # Hybrid BM25 + Qdrant dense vector retrieval
│   ├── eval/                       # Ragas evaluation & benchmark datasets
│   ├── tests/
│   │   └── test_health.py          # Pytest unit & health tests
│   ├── requirements.txt            # FastAPI, LangGraph, Qdrant, Ragas, etc.
│   └── .env.example                # Backend environment configuration template
│
├── frontend/
│   ├── app/
│   │   ├── layout.tsx              # Root HTML shell with dark theme
│   │   ├── page.tsx                # Sleek dark-mode AuditPulse UI & Monaco Editor
│   │   └── globals.css             # Tailwind CSS styles & design tokens
│   ├── public/                     # Static assets
│   ├── package.json                # Next.js 14, Lucide React, Monaco Editor
│   ├── tsconfig.json               # TypeScript configuration
│   ├── tailwind.config.ts          # Tailwind styling configuration
│   └── next.config.mjs             # Next.js runtime configuration
│
└── .gitignore                      # Git exclusion rules
```

---

## 🚀 Quickstart

### 1. Backend (FastAPI)

```bash
# Navigate to backend
cd backend

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Start development server
uvicorn app.main:app --reload --port 8000
```

- API Documentation: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health Endpoint: [http://localhost:8000/health](http://localhost:8000/health)
- SSE Streaming Endpoint: [http://localhost:8000/api/v1/agent/stream](http://localhost:8000/api/v1/agent/stream)

#### Running Backend Tests:
```bash
cd backend
pytest -v
```

### 2. Frontend (Next.js 14 App Router)

```bash
# Navigate to frontend
cd frontend

# Start Next.js development server
npm run dev
```

- Dashboard: [http://localhost:3000](http://localhost:3000)

---

## ⚡ Real-Time Streaming Architecture (SSE)

AuditPulse AI uses a Server-Sent Events (SSE) streaming pipeline powered by LangGraph:
1. Client issues a `POST /api/v1/agent/stream` with query or target PR URL.
2. FastAPI connects to `agent_app.astream(initial_state)` iterating through graph nodes.
3. Every execution step (`router_node` ➔ `static_analysis_node` / `retriever_node` ➔ `synthesis_node`) yields formatted JSON events.
4. Next.js dashboard decodes incoming chunks in real-time, animating the execution trail, live updating Monaco Editor diffs, and streaming Markdown audit reports before receiving the terminal `data: [DONE]` signal.

---

## 🛠️ Tech Stack

- **Backend**: Python 3.14, FastAPI, Uvicorn, LangGraph, LangChain Core, Qdrant Client, Rank-BM25, Ragas, Pytest, HTTPX.
- **Frontend**: Next.js 14 (App Router), TypeScript, Tailwind CSS, Monaco Editor (`@monaco-editor/react`), Lucide React.

