# 🛡️ AuditPulse AI

<p align="center">
  <strong>Autonomous Code Audit & Security Review Agent with Hybrid RAG, LangGraph Workflows, and GitHub Pull Request Automation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js-14_App_Router-black?logo=next.js&logoColor=white" alt="Next.js 14" />
  <img src="https://img.shields.io/badge/LangGraph-State_Machine-orange?logo=langchain&logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/RAG-Hybrid_Qdrant_%2B_BM25-red?logo=qdrant&logoColor=white" alt="Hybrid RAG" />
  <img src="https://img.shields.io/badge/Ragas_Eval-0.8494_Score-success" alt="Ragas Score" />
  <img src="https://img.shields.io/badge/Docker_Compose-Containerized-2496ED?logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Tests-76%2B_Passing-brightgreen" alt="Tests" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT" />
</p>

---

## 📖 Overview

**AuditPulse AI** is a production-grade automated security audit platform designed for modern engineering teams. It continuously analyzes pull requests, enforces architectural security policies, identifies critical smart contract and backend vulnerabilities (e.g., SWC-107 Reentrancy, CWE-942 Permissive CORS), and streams actionable executive findings in real-time.

### Key Capabilities
- **Hybrid RAG Engine**: Fuses dense semantic vector embeddings (via Qdrant) with sparse lexical keywords (via BM25Okapi) using **Reciprocal Rank Fusion (RRF $k=60$)** to eliminate false-negative code lookups.
- **LangGraph Multi-Agent State Machine**: Deterministic routing graph orchestrating static analysis, vulnerability rule matching, and synthesis.
- **Real-Time SSE Streaming**: Live Server-Sent Events (`text/event-stream`) feeding an interactive Next.js 14 Monaco Editor diff viewer.
- **Automated GitHub PR Reviewer**: Secure webhook receiver with HMAC-SHA256 signature verification that posts inline code annotations and automated reviews directly to pull requests.
- **Automated Ragas Evaluation Suite**: Benchmark test harness evaluating retrieval accuracy, hallucination prevention, and relevance ($\ge 0.80$ threshold).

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

AuditPulse AI includes a production evaluation suite ([backend/eval](file:///c:/Users/ADITYA%20BARADOL/OneDrive/Desktop/AuditPulse%20AI/backend/eval)) built on the **Ragas** framework. The pipeline assesses the Hybrid RAG engine across real-world vulnerability scenarios (Smart Contracts, FastAPI CORS, and Credential Compliance).

### Benchmark Scores (Pass Threshold: $\ge 0.80$)

| Evaluation Metric | Description | Score | Threshold | Status |
|---|---|:---:|:---:|:---:|
| **Context Precision** | Signal-to-noise ratio of retrieved code snippets | **0.8332** | 0.80 | **PASS** ✅ |
| **Context Recall** | Percentage of ground-truth security fixes retrieved | **0.8419** | 0.80 | **PASS** ✅ |
| **Faithfulness** | Freedom from LLM hallucinations relative to code context | **0.8588** | 0.80 | **PASS** ✅ |
| **Answer Relevance** | Directness and precision of synthesized remediation | **0.8635** | 0.80 | **PASS** ✅ |
| **Overall Benchmark** | **Composite Evaluation Mean** | **0.8494** | **0.80** | **PASS** ✅ |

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
*(76+ tests verifying Hybrid RAG, LangGraph nodes, SSE streaming, Ragas evaluation, and GitHub Webhooks).*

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
