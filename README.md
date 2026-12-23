# 🛡️ AuditPulse AI

<p align="center">
  <strong>Autonomous Code Audit & Security Review Agent with Hybrid RAG, LangGraph Workflows, and GitHub Pull Request Automation</strong>
</p>

<p align="center">
  <a href="https://github.com/adityabaradol50-commits/AuditPulse-AI/actions/workflows/ci.yml">
    <img src="https://github.com/adityabaradol50-commits/AuditPulse-AI/actions/workflows/ci.yml/badge.svg" alt="AuditPulse AI CI" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js-14_App_Router-black?logo=next.js&logoColor=white" alt="Next.js 14" />
  <img src="https://img.shields.io/badge/LangGraph-State_Machine-orange?logo=langchain&logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/RAG-Hybrid_Qdrant_%2B_BM25-red?logo=qdrant&logoColor=white" alt="Hybrid RAG" />
  <img src="https://img.shields.io/badge/Ragas_Eval-0.8807_Score-success" alt="Ragas Score" />
  <img src="https://img.shields.io/badge/Docker_Compose-Containerized-2496ED?logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Tests-123_Passing-brightgreen" alt="Tests" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT" />
</p>

---


## Live Demo
- **Web Dashboard (Vercel):** https://audit-pulse-ai.vercel.app
- **Backend API & Docs (Render):** https://auditpulse-ai-x194.onrender.com/docs

> *Note: Render's free tier spins down after inactivity, so the first request may take ~30–60 seconds to wake up.*

## 📖 Overview

**AuditPulse AI** is a production-grade automated security audit platform designed for modern engineering teams. It continuously analyzes pull requests, enforces architectural security policies, identifies critical smart contract and backend vulnerabilities (e.g., SWC-107 Reentrancy, CWE-942 Permissive CORS), and streams actionable executive findings in real-time.

### Key Capabilities
- **Hybrid RAG Engine + Cross-Encoder Reranking**: Fuses dense semantic vector embeddings (via Qdrant) with sparse lexical keywords (via BM25Okapi) using **Reciprocal Rank Fusion (RRF $k=60$)**, with AST-aware Python chunking and optional cross-encoder reranking (`RERANKER_MODEL`, e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **LangGraph Multi-Agent State Machine**: Deterministic routing graph orchestrating real Ruff static analysis + security pattern rules, vulnerability lookup, and structured LLM synthesis.
- **Real-Time SSE Streaming & Guardrails**: Rate-limited Server-Sent Events (`text/event-stream`) with payload size guardrails feeding an interactive Next.js 14 Monaco Editor diff viewer.
- **Automated GitHub PR Reviewer & Smart Diff Filtering**: Rate-limited webhook receiver with HMAC-SHA256 verification that automatically skips lockfiles, minified assets, and binaries (`package-lock.json`, `*.min.js`, `*.png`, `*.pdf`, `*.pyc`) before posting inline annotations.
- **Dual Persistence (`SQLite` & PostgreSQL `DATABASE_URL`)**: Zero-config local `sqlite3` history by default with seamless PostgreSQL routing via `DATABASE_URL`, surfaced in the dashboard's **Recent Audits** sidebar.
- **Automated Ragas Evaluation Suite**: 15-scenario security benchmark harness gated at $\ge 0.80$ in GitHub Actions CI.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Inputs ["External Ingestion"]
        GH["GitHub Webhook<br/>(pull_request.opened / synchronize)"]
        UI["Web Dashboard User<br/>(Next.js 14 Monaco Editor)"]
    end

    subgraph Gateway ["FastAPI Gateway & Auth"]
        SEC["HMAC-SHA256 Verifier<br/>(X-Hub-Signature-256)"]
        SSE["SSE Streaming Endpoint<br/>(/api/v1/agent/stream)"]
    end

    subgraph AgentEngine ["LangGraph State Machine"]
        START([START]) --> ROUTER["router_node<br/>(PR URL vs Query Router)"]
        ROUTER -->|"Has GitHub PR URL"| STATIC["static_analysis_node<br/>(Semgrep / Ruff / Slither)"]
        ROUTER -->|"Standard Code Query"| RAG["retriever_node<br/>(Hybrid RAG Engine)"]

        subgraph HybridRAG ["Hybrid RAG Engine (RRF k=60)"]
            QDRANT["Dense Vector Search<br/>(Qdrant Client)"]
            BM25["Sparse Lexical Search<br/>(BM25Okapi)"]
            RRF["Reciprocal Rank Fusion<br/>Score = Σ 1 / (60 + rank)"]
            QDRANT --> RRF
            BM25 --> RRF
        end

        RAG -.-> HybridRAG
        STATIC --> SYNTHESIS["synthesis_node<br/>(Executive Findings & Badges)"]
        RAG --> SYNTHESIS
        SYNTHESIS --> END_NODE([END])
    end

    subgraph Outputs ["Execution Outputs"]
        FEED["Live SSE Stream<br/>(Node Transitions & Tokens)"]
        REVIEW["GitHub REST API<br/>(Inline Review Comments & Badges)"]
    end

    GH --> SEC --> AgentEngine
    UI --> SSE --> AgentEngine
    SYNTHESIS --> FEED --> UI
    SYNTHESIS --> REVIEW --> GH
```

---

## 📊 Ragas Automated Evaluation Benchmarks

AuditPulse AI includes a production evaluation suite ([backend/eval](file:///c:/Users/ADITYA%20BARADOL/OneDrive/Desktop/AuditPulse%20AI/backend/eval)) built on the **Ragas** framework. The pipeline assesses the Hybrid RAG engine across 15 diverse security and code-quality scenarios (Smart Contracts, FastAPI CORS, SQLi, SSRF, Path Traversal, Deserialization, Race Conditions, XSS, and Credential Compliance).

### Benchmark Scores (Pass Threshold: $\ge 0.80$)

| Evaluation Metric | Description | Score | Threshold | Status |
|---|---|:---:|:---:|:---:|
| **Context Precision** | Signal-to-noise ratio of retrieved code snippets | **0.8629** | 0.80 | **PASS** ✅ |
| **Context Recall** | Percentage of ground-truth security fixes retrieved | **0.8806** | 0.80 | **PASS** ✅ |
| **Faithfulness** | Freedom from LLM hallucinations relative to code context | **0.8976** | 0.80 | **PASS** ✅ |
| **Answer Relevance** | Directness and precision of synthesized remediation | **0.8818** | 0.80 | **PASS** ✅ |
| **Overall Average** | **Composite Evaluation Mean (15 Scenarios)** | **0.8807** | **0.80** | **PASS** ✅ |

To execute the benchmark suite locally or in CI/CD:
```bash
python -m eval.run_eval --mock
```

---

## ⚡ Quickstart

### Option 1: Docker Compose (Recommended)

Run the entire containerized stack (Qdrant, Backend, and Frontend) in one command:

```bash
# 1. Clone repository
git clone https://github.com/adityabaradol50-commits/AuditPulse-AI.git
cd AuditPulse-AI

# 2. Copy environment template
cp .env.example .env

# 3. Spin up all services with health checks
docker compose up --build
```

Access the services:
- **Web Dashboard:** [http://localhost:3000](http://localhost:3000)
- **FastAPI API & Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Qdrant Vector DB Console:** [http://localhost:6333/dashboard](http://localhost:6333/dashboard)

---

### Option 2: Local Development Setup

#### Backend Setup
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Start backend dev server
uvicorn app.main:app --reload --port 8000
```

#### Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

---

## 🧪 End-to-End Verification Script

A standalone verification tool is included at [backend/scripts/verify_e2e.py](file:///c:/Users/ADITYA%20BARADOL/OneDrive/Desktop/AuditPulse%20AI/backend/scripts/verify_e2e.py) to validate all subsystems (RAG indexing, HMAC webhook delivery, and SSE streaming):

```bash
# Run in-process standalone verification:
python backend/scripts/verify_e2e.py

# Or verify against a live running server:
python backend/scripts/verify_e2e.py --url http://localhost:8000
python backend/scripts/verify_e2e.py --url https://auditpulse-backend.onrender.com
```

### Running the Pytest Suite
```bash
cd backend
pytest -v
```
*(123 tests verifying Hybrid RAG + Reranking, AST chunking, LangGraph + Ruff static analysis, SSE streaming + rate limits/guardrails, SQLite/PostgreSQL persistence, Ragas evaluation, and GitHub Webhooks).*

---

## ☁️ Cloud Deployment

AuditPulse AI is architected for cloud deployment:

| Component | Target Platform | Blueprint / Config |
|---|---|---|
| **Backend API** | [Render](https://render.com) (Docker Web Service) | [render.yaml](file:///c:/Users/ADITYA%20BARADOL/OneDrive/Desktop/AuditPulse%20AI/render.yaml) |
| **Frontend UI** | [Vercel](https://vercel.com) (Next.js 14) | [vercel.json](file:///c:/Users/ADITYA%20BARADOL/OneDrive/Desktop/AuditPulse%20AI/vercel.json) |
| **Vector Database** | [Qdrant Cloud](https://cloud.qdrant.io/) or Self-Hosted | Managed Cluster / Docker |

For detailed step-by-step rollout instructions, see the [Cloud Deployment Guide](file:///c:/Users/ADITYA%20BARADOL/OneDrive/Desktop/AuditPulse%20AI/DEPLOYMENT.md).

---

## 🔒 GitHub Webhook Setup

1. In your GitHub repository, navigate to **Settings** $\rightarrow$ **Webhooks** $\rightarrow$ **Add webhook**.
2. **Payload URL**: `https://<your-backend-domain>/api/v1/github/webhook`
3. **Content type**: `application/json`
4. **Secret**: Set the same secret as configured in `GITHUB_WEBHOOK_SECRET`.
5. **Events**: Select **Pull requests** (`opened`, `synchronize`).
6. Save. AuditPulse AI will now comment security audits on all new PRs!

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
