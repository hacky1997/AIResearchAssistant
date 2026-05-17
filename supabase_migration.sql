-- ============================================================
-- AI Research Assistant — Supabase schema migration
-- Run this in the Supabase SQL editor (Project → SQL Editor)
-- ============================================================

-- Enable pgvector for paper embeddings (Module 1)
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================
-- Sessions
-- ============================================================
CREATE TABLE IF NOT EXISTS sessions (
    session_id        TEXT PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    pipeline_count    INTEGER NOT NULL DEFAULT 0,
    openai_key_enc    TEXT NOT NULL,          -- Fernet-encrypted
    anthropic_key_enc TEXT,
    mistral_key_enc   TEXT
);

-- Auto-delete sessions older than 2 hours (matches Redis TTL)
-- Run this as a pg_cron job in Supabase:
-- SELECT cron.schedule('purge-old-sessions', '*/30 * * * *',
--   $$DELETE FROM sessions WHERE created_at < NOW() - INTERVAL '2 hours'$$);

-- ============================================================
-- Pipelines
-- ============================================================
CREATE TABLE IF NOT EXISTS pipelines (
    pipeline_id   TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    status        TEXT NOT NULL DEFAULT 'pending',
    current_stage TEXT NOT NULL DEFAULT 'input_gateway',
    generate_ppt  BOOLEAN NOT NULL DEFAULT FALSE,
    error         TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pipelines_session ON pipelines(session_id);
CREATE INDEX IF NOT EXISTS idx_pipelines_status  ON pipelines(status);

-- ============================================================
-- Pipeline stage results
-- ============================================================
CREATE TABLE IF NOT EXISTS pipeline_stages (
    id           BIGSERIAL PRIMARY KEY,
    pipeline_id  TEXT NOT NULL REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    stage        TEXT NOT NULL,
    status       TEXT NOT NULL,
    summary      TEXT,
    error        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (pipeline_id, stage)
);

CREATE INDEX IF NOT EXISTS idx_stages_pipeline ON pipeline_stages(pipeline_id);

-- ============================================================
-- Research intents (Module 0 output)
-- ============================================================
CREATE TABLE IF NOT EXISTS pipeline_intents (
    pipeline_id       TEXT PRIMARY KEY REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    topic             TEXT NOT NULL,
    domain            TEXT,
    sub_domain        TEXT,
    problem_statement TEXT,
    keywords          TEXT[] DEFAULT '{}',
    source            TEXT NOT NULL,
    specificity       TEXT NOT NULL,
    year_from         INTEGER NOT NULL,
    year_to           INTEGER NOT NULL,
    preferred_venues  TEXT[] DEFAULT '{}',
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Topic suggestions (Module 0 inference path)
-- ============================================================
CREATE TABLE IF NOT EXISTS pipeline_suggestions (
    pipeline_id  TEXT PRIMARY KEY REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    suggestions  JSONB NOT NULL DEFAULT '[]',
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Papers (Module 1 output)
-- ============================================================
CREATE TABLE IF NOT EXISTS papers (
    id              BIGSERIAL PRIMARY KEY,
    pipeline_id     TEXT NOT NULL REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    doi             TEXT,
    title           TEXT NOT NULL,
    abstract        TEXT,
    authors         TEXT[] DEFAULT '{}',
    year            INTEGER,
    venue           TEXT,
    sjr_quartile    TEXT,                       -- 'Q1', 'Q2', etc.
    citation_count  INTEGER DEFAULT 0,
    pdf_url         TEXT,
    embedding       vector(384),                -- all-MiniLM-L6-v2 output dim
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (pipeline_id, doi)
);

CREATE INDEX IF NOT EXISTS idx_papers_pipeline ON papers(pipeline_id);
-- Cosine similarity index for semantic search (Module 1 retrieval)
CREATE INDEX IF NOT EXISTS idx_papers_embedding
    ON papers USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- ============================================================
-- Feynman summaries (Module 4 output)
-- ============================================================
CREATE TABLE IF NOT EXISTS paper_summaries (
    id           BIGSERIAL PRIMARY KEY,
    pipeline_id  TEXT NOT NULL REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    paper_id     BIGINT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    summary_md   TEXT NOT NULL,
    word_count   INTEGER,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Venue rankings (Module 5 output)
-- ============================================================
CREATE TABLE IF NOT EXISTS venue_rankings (
    id             BIGSERIAL PRIMARY KEY,
    pipeline_id    TEXT NOT NULL REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    rank           INTEGER NOT NULL,
    venue_name     TEXT NOT NULL,
    venue_type     TEXT,                    -- 'journal' or 'conference'
    sjr_score      NUMERIC,
    impact_factor  NUMERIC,
    acceptance_rate NUMERIC,
    rationale      TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_venues_pipeline ON venue_rankings(pipeline_id);

-- ============================================================
-- Gap analysis (Module 5 output)
-- ============================================================
CREATE TABLE IF NOT EXISTS gap_analysis (
    pipeline_id   TEXT PRIMARY KEY REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    gaps          JSONB NOT NULL DEFAULT '[]',   -- array of gap objects
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Datasets (Module 6 output)
-- ============================================================
CREATE TABLE IF NOT EXISTS datasets (
    id           BIGSERIAL PRIMARY KEY,
    pipeline_id  TEXT NOT NULL REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    source       TEXT NOT NULL,             -- 'huggingface', 'kaggle', 'uci'
    url          TEXT,
    licence      TEXT,
    size_mb      NUMERIC,
    year         INTEGER,
    citation_doi TEXT,
    description  TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_datasets_pipeline ON datasets(pipeline_id);

-- ============================================================
-- LaTeX drafts (Module 7 output, versioned)
-- ============================================================
CREATE TABLE IF NOT EXISTS latex_drafts (
    id           BIGSERIAL PRIMARY KEY,
    pipeline_id  TEXT NOT NULL REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    version      INTEGER NOT NULL DEFAULT 1,
    filename     TEXT NOT NULL,             -- e.g. 2026_AI_Agents_v1.tex
    storage_path TEXT NOT NULL,             -- Supabase Storage path
    is_final     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (pipeline_id, version)
);

-- ============================================================
-- HITL decisions (Module 8)
-- ============================================================
CREATE TABLE IF NOT EXISTS hitl_decisions (
    pipeline_id       TEXT PRIMARY KEY REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    action            TEXT NOT NULL,        -- 'approve', 'edit', 'reject'
    edited_latex      TEXT,
    rejection_reason  TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Results sources (Module 10)
-- ============================================================
CREATE TABLE IF NOT EXISTS pipeline_results_sources (
    pipeline_id      TEXT PRIMARY KEY REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    source           TEXT NOT NULL,         -- 'huggingface' or 'google_drive'
    hf_repo_id       TEXT,
    drive_folder_url TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Pipeline outputs (signed URLs, post-completion)
-- ============================================================
CREATE TABLE IF NOT EXISTS pipeline_outputs (
    pipeline_id      TEXT PRIMARY KEY REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    latex_url        TEXT,
    pdf_url          TEXT,
    notebook_url     TEXT,
    ppt_url          TEXT,
    summaries_url    TEXT,
    gap_report_url   TEXT,
    venue_list       JSONB DEFAULT '[]',
    expires_at       TIMESTAMPTZ,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- Row-level security
-- Enable RLS on all tables so only the service key can write.
-- The frontend never talks to Supabase directly — all access
-- goes through the FastAPI backend with the service key.
-- ============================================================
ALTER TABLE sessions                  ENABLE ROW LEVEL SECURITY;
ALTER TABLE pipelines                 ENABLE ROW LEVEL SECURITY;
ALTER TABLE pipeline_stages           ENABLE ROW LEVEL SECURITY;
ALTER TABLE pipeline_intents          ENABLE ROW LEVEL SECURITY;
ALTER TABLE pipeline_suggestions      ENABLE ROW LEVEL SECURITY;
ALTER TABLE papers                    ENABLE ROW LEVEL SECURITY;
ALTER TABLE paper_summaries           ENABLE ROW LEVEL SECURITY;
ALTER TABLE venue_rankings            ENABLE ROW LEVEL SECURITY;
ALTER TABLE gap_analysis              ENABLE ROW LEVEL SECURITY;
ALTER TABLE datasets                  ENABLE ROW LEVEL SECURITY;
ALTER TABLE latex_drafts              ENABLE ROW LEVEL SECURITY;
ALTER TABLE hitl_decisions            ENABLE ROW LEVEL SECURITY;
ALTER TABLE pipeline_results_sources  ENABLE ROW LEVEL SECURITY;
ALTER TABLE pipeline_outputs          ENABLE ROW LEVEL SECURITY;

-- Service role bypasses RLS — backend uses service key, so this is correct.
-- No anon/public policies needed since the frontend doesn't hit Supabase directly.
