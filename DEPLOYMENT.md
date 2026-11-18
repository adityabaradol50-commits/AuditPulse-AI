# 🚀 AuditPulse AI — Cloud Deployment Checklist

This guide covers deploying the **AuditPulse AI** stack to production across **Render** (FastAPI Backend) and **Vercel** (Next.js Dashboard).

---

## 1. Backend Deployment (Render Blueprint)

### Option A: Using the Render Blueprint (`render.yaml`)
1. Log in to [Render](https://dashboard.render.com/).
2. Click **New +** $\rightarrow$ **Blueprint**.
3. Connect your repository: `adityabaradol50-commits/AuditPulse-AI`.
4. Render will automatically detect `render.yaml` and configure the `auditpulse-backend` Docker Web Service.
5. In the **Environment Variables** prompt, fill in:
   - `QDRANT_URL`: URL to your Qdrant cluster (e.g. `https://xyz-cluster.qdrant.io:6333` or leave empty for in-memory fallback).
   - `QDRANT_API_KEY`: Qdrant API key (if using managed cluster).
   - `OPENAI_API_KEY` or `GROQ_API_KEY`: LLM API key.
   - `GITHUB_WEBHOOK_SECRET`: A secret string (e.g. `generate a secure random token`).
   - `GITHUB_TOKEN`: GitHub Personal Access Token (PAT) with `repo` scope for posting PR review comments.
6. Click **Apply**.
7. Once deployed, your backend will be live at:
   `https://auditpulse-backend.onrender.com` (or your assigned Render sub-domain).
   - Health check URL: `https://auditpulse-backend.onrender.com/health`
   - Webhook URL: `https://auditpulse-backend.onrender.com/api/v1/github/webhook`

---

## 2. Frontend Deployment (Vercel)

1. Log in to [Vercel](https://vercel.com/dashboard).
2. Click **Add New...** $\rightarrow$ **Project**.
3. Import your GitHub repository: `adityabaradol50-commits/AuditPulse-AI`.
4. In the configuration screen:
   - **Framework Preset:** `Next.js`
   - **Root Directory:** Edit $\rightarrow$ select `frontend`
5. Expand **Environment Variables** and add:
   - `NEXT_PUBLIC_API_URL` = `https://auditpulse-backend.onrender.com`
   - `NEXT_PUBLIC_STREAM_URL` = `https://auditpulse-backend.onrender.com/api/v1/agent/stream`
6. Click **Deploy**.

---

## 3. GitHub Webhook Configuration

To enable automated PR security audits:
1. Navigate to your target GitHub repository $\rightarrow$ **Settings** $\rightarrow$ **Webhooks** $\rightarrow$ **Add webhook**.
2. **Payload URL:** `https://auditpulse-backend.onrender.com/api/v1/github/webhook`
3. **Content type:** `application/json`
4. **Secret:** Same value as `GITHUB_WEBHOOK_SECRET` in your backend environment variables.
5. **Which events would you like to trigger this webhook?**
   - Select **Let me select individual events**.
   - Check **Pull requests**.
6. Ensure **Active** is checked, then click **Add webhook**.

Whenever a Pull Request is opened or synchronized, AuditPulse AI will automatically analyze the diff and submit inline code reviews!

