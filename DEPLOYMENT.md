# Deployment Guide

End-to-end instructions for deploying the AI Research Assistant.
Free tier only. Estimated time: 45 minutes.

---

## What you'll have at the end

- **Backend API** on Railway: `https://your-app.railway.app`
- **Frontend UI** on Vercel: `https://your-app.vercel.app`
- **Database + Storage** on Supabase (free, 500MB)
- **Session cache** on Upstash Redis (free, 10k req/day)

---

## Prerequisites

- GitHub account (for Railway + Vercel auto-deploy)
- Node.js 18+ installed locally (for frontend dev)
- Python 3.10+ installed locally

---

## Step 1 — Fork and clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/research-assistant
cd research-assistant
```

---

## Step 2 — Generate the session encryption key

This key encrypts user API keys at rest. Generate it once and keep it secret.

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Copy the output. You'll set it as `SESSION_ENCRYPTION_KEY` in Railway.

---

## Step 3 — Set up Supabase

1. Go to [supabase.com](https://supabase.com) → **New project**
2. Choose a region close to your Railway deployment (US East or EU West)
3. Note your **Project URL** and **service role key** (Settings → API)
4. Open the **SQL Editor** and run the full contents of `supabase_migration.sql`
5. Enable pgvector: in the SQL Editor, run:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```

---

## Step 4 — Set up Upstash Redis

1. Go to [upstash.com](https://upstash.com) → **Create database**
2. Select **Free tier** → choose the same region as Railway
3. Copy the **Redis URL** — it starts with `rediss://`

---

## Step 5 — Deploy backend to Railway

1. Go to [railway.app](https://railway.app) → **New project** → **Deploy from GitHub repo**
2. Select your forked repo
3. Railway auto-detects the `Dockerfile` and begins deploying
4. Go to **Variables** and add these environment variables:

```
SESSION_ENCRYPTION_KEY   = <generated in Step 2>
SUPABASE_URL             = https://your-project.supabase.co
SUPABASE_SERVICE_KEY     = eyJ...
REDIS_URL                = rediss://default:...@hostname.upstash.io:6379
ALLOWED_ORIGINS          = http://localhost:3000
LOG_FORMAT               = json
LOG_LEVEL                = INFO
```

5. Railway assigns you a URL like `https://your-app.railway.app`
6. Test it: `curl https://your-app.railway.app/health` should return `{"status":"ok",...}`

> **Note:** The Dockerfile attempts to download the Scimago CSV at build time.
> If it fails (network blocked), the system falls back to the 15-journal sample.
> For production, run `python scripts/download_scimago.py` locally and commit
> `module1/data/scimago.csv` to your repo before deploying.

---

## Step 6 — Deploy frontend to Vercel

The frontend is a Next.js app in the `frontend/` directory.

```bash
cd frontend
npm install
npm run dev   # test locally first
```

Deploy:
1. Go to [vercel.com](https://vercel.com) → **New project** → import your GitHub repo
2. Set **Root Directory** to `frontend`
3. Add environment variable:
   ```
   NEXT_PUBLIC_API_URL = https://your-app.railway.app
   ```
4. Deploy → Vercel gives you `https://your-app.vercel.app`
5. Go back to Railway and update `ALLOWED_ORIGINS`:
   ```
   ALLOWED_ORIGINS = http://localhost:3000,https://your-app.vercel.app
   ```

---

## Step 7 — Verify end-to-end

```bash
# 1. Create a session
curl -X POST https://your-app.railway.app/session \
  -H "Content-Type: application/json" \
  -d '{"openai_api_key": "sk-your-key-here"}'
# Returns: {"session_id": "uuid"}

# 2. Start a pipeline
curl -X POST https://your-app.railway.app/pipeline \
  -H "Content-Type: application/json" \
  -d '{"session_id": "uuid", "topic": "sparse attention for clinical NLP"}'
# Returns: {"pipeline_id": "uuid", "status": "running", ...}

# 3. Poll status
curl https://your-app.railway.app/pipeline/UUID/status
```

---

## Monitoring

The `/metrics/summary` endpoint returns pipeline counts and service health:

```bash
curl https://your-app.railway.app/metrics/summary
```

For alerts, poll this endpoint from:
- **UptimeRobot** (free, checks every 5 min, sends email alerts)
- **Grafana Cloud** free tier (custom JSON metrics dashboard)

Railway's built-in health check calls `/health` automatically.

---

## Cost summary at <100 users

| Service         | Free tier limit            | Likely usage         |
|-----------------|---------------------------|----------------------|
| Railway         | 500 hr/month              | ~50–200 hr/month     |
| Supabase        | 500MB DB, 1GB storage     | ~50MB/month          |
| Upstash Redis   | 10,000 req/day            | ~500–2000 req/day    |
| Vercel          | Unlimited static          | No limit concern     |
| LLM APIs        | **User-paid (not you)**   | ~$0.10–$0.40/pipeline |

Total server cost to you: **$0/month** at <100 users.

---

## Scimago CSV (important for production)

The Scimago CSV enables Q1 journal validation. Without it, all papers
are classified as unvalidated.

```bash
# Download once (requires network access to scimagojr.com)
python scripts/download_scimago.py

# Then commit it
git add module1/data/scimago.csv
git commit -m "Add Scimago Q1 journal database"
git push
```

The file is ~4MB and changes annually. Re-download each January.

---

## Troubleshooting

**Railway deploy fails:**
- Check build logs — most failures are missing env vars
- The Scimago download failing at build time is non-fatal (warning, not error)

**`/health` returns 502:**
- Railway container may be sleeping (free tier sleeps after 30min inactivity)
- First request after sleep takes 5–15s to cold-start

**Session creation fails with 500:**
- `SESSION_ENCRYPTION_KEY` not set or malformed
- Must be a valid Fernet key (44 base64 chars ending in `=`)

**Pipeline stuck at `pending`:**
- Check that Supabase `SUPABASE_SERVICE_KEY` is the **service role key**, not the anon key
- Anon key has RLS restrictions that block writes from the backend

**Semantic Scholar returns no results:**
- API is rate-limited (100 req/5min on free tier)
- Get a free API key at https://www.semanticscholar.org/product/api
- Set `SEMANTIC_SCHOLAR_API_KEY` in Railway
