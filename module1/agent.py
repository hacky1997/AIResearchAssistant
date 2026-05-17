"""
module1/agent.py

Literature Search Agent — the public interface for Module 1.

This is what the pipeline calls. It orchestrates:
  1. Fetch from Semantic Scholar (primary)
  2. Fetch from arXiv if SS results are insufficient (fallback)
  3. CrossRef enrichment for missing ISSN/DOI
  4. Q1 validation via Scimago
  5. Deduplication by DOI, then by title similarity
  6. Storage to Supabase (papers table) + pgvector embeddings
  7. Returns a LiteratureResult with stats and paper list

Minimum result threshold: 10 Q1 papers.
If threshold not met after SS + arXiv, the agent widens the query
by dropping sub_domain and retrying with domain only (one retry max).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from core.models import ResearchIntent
from module1.fetcher import (
    Paper,
    enrich_with_crossref,
    fetch_from_arxiv,
    fetch_from_semantic_scholar,
)
from module1.scimago import validate_journal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_Q1_PAPERS      = 10     # minimum acceptable Q1 paper count
MAX_FETCH_RESULTS  = 80     # how many papers to fetch per source
DEDUP_TITLE_CHARS  = 60     # characters used for title dedup fingerprint


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class LiteratureResult:
    """Output of the Literature Search Agent."""
    intent:        ResearchIntent
    papers:        list[Paper]           = field(default_factory=list)
    q1_papers:     list[Paper]           = field(default_factory=list)
    arxiv_papers:  list[Paper]           = field(default_factory=list)  # not Q1-validated
    query_used:    str                   = ""
    widened:       bool                  = False  # True if query was widened
    total_fetched: int                   = 0
    total_q1:      int                   = 0

    def summary(self) -> str:
        return (
            f"Fetched {self.total_fetched} papers total | "
            f"{self.total_q1} Q1 validated | "
            f"{len(self.arxiv_papers)} arXiv preprints | "
            f"Query: '{self.query_used}'"
            + (" [widened]" if self.widened else "")
        )


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def _title_fingerprint(title: str) -> str:
    """
    Strips punctuation and lowercases the first N chars of a title.
    Used as a secondary dedup key when DOIs are absent.
    """
    cleaned = "".join(c.lower() for c in title if c.isalnum() or c.isspace())
    return " ".join(cleaned.split())[:DEDUP_TITLE_CHARS]


def _deduplicate(papers: list[Paper]) -> list[Paper]:
    """
    Remove duplicate papers. Priority:
      1. Exact DOI match (most reliable)
      2. Title fingerprint match (catches same paper from SS + arXiv)
    Keeps the version with more metadata (prefer SS over arXiv).
    """
    seen_dois:   set[str] = set()
    seen_titles: set[str] = set()
    result: list[Paper] = []

    # Sort so Semantic Scholar papers come first (more metadata)
    sorted_papers = sorted(papers, key=lambda p: 0 if p.source == "semantic_scholar" else 1)

    for paper in sorted_papers:
        # DOI dedup
        if paper.doi:
            norm_doi = paper.doi.strip().lower()
            if norm_doi in seen_dois:
                continue
            seen_dois.add(norm_doi)

        # Title dedup
        fp = _title_fingerprint(paper.title)
        if fp in seen_titles:
            continue
        seen_titles.add(fp)

        result.append(paper)

    return result


# ---------------------------------------------------------------------------
# Q1 validation pass
# ---------------------------------------------------------------------------

def _validate_papers(papers: list[Paper]) -> list[Paper]:
    """
    Runs each paper through the Scimago validator.
    Sets paper.is_q1 and paper.sjr_quartile in-place.
    Returns papers with validation fields populated.
    arXiv-only papers (no ISSN) are flagged is_q1=False, quartile="preprint".
    """
    for paper in papers:
        if paper.source == "arxiv" and not paper.issn:
            paper.is_q1 = False
            paper.sjr_quartile = "preprint"
            continue

        result = validate_journal(issn=paper.issn, title=paper.venue)
        paper.is_q1      = result.is_q1
        paper.sjr_quartile = result.quartile

    return papers


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store_papers(pipeline_id: str, papers: list[Paper]) -> None:
    """
    Stores papers in Supabase `papers` table.
    Skips papers already stored (upsert on pipeline_id + doi).
    Embedding generation deferred to a separate async step (Module 2 storage layer).
    """
    try:
        from supabase import create_client
        db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

        rows = []
        for p in papers:
            rows.append({
                "pipeline_id":    pipeline_id,
                "doi":            p.doi,
                "title":          p.title,
                "abstract":       p.abstract,
                "authors":        p.authors,
                "year":           p.year,
                "venue":          p.venue,
                "sjr_quartile":   p.sjr_quartile,
                "citation_count": p.citation_count,
                "pdf_url":        p.pdf_url,
                # embedding: set to null for now, filled by embedding job
            })

        # Batch upsert — Supabase handles duplicates via UNIQUE(pipeline_id, doi)
        if rows:
            db.table("papers").upsert(rows, on_conflict="pipeline_id,doi").execute()
            logger.info(f"Stored {len(rows)} papers for pipeline {pipeline_id}")

    except Exception as e:
        # Storage failure is non-fatal at this stage — results are still returned
        logger.error(f"Paper storage failed: {e}")


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

def run_literature_search(
    intent: ResearchIntent,
    pipeline_id: Optional[str] = None,
    ss_api_key: Optional[str] = None,
    store: bool = True,
) -> LiteratureResult:
    """
    Main entry point for Module 1.

    Args:
        intent      : ResearchIntent from Module 0
        pipeline_id : Pipeline ID for storage (optional — skip storage if None)
        ss_api_key  : Semantic Scholar API key (optional, increases rate limit)
        store       : Whether to persist papers to Supabase

    Returns:
        LiteratureResult with validated papers
    """
    result = LiteratureResult(intent=intent)

    # ── Step 1: Build search query from intent ──────────────────────────────
    query = intent.to_search_query()
    result.query_used = query
    logger.info(f"[Module 1] Search query: '{query}' | Years: {intent.year_from}–{intent.year_to}")

    # ── Step 2: Fetch from Semantic Scholar ─────────────────────────────────
    ss_papers: list[Paper] = []
    try:
        ss_papers = fetch_from_semantic_scholar(
            query=query,
            year_from=intent.year_from,
            year_to=intent.year_to,
            max_results=MAX_FETCH_RESULTS,
            api_key=ss_api_key,
        )
        logger.info(f"[Module 1] Semantic Scholar: {len(ss_papers)} papers")
    except Exception as e:
        logger.warning(f"[Module 1] Semantic Scholar failed: {e}. Falling back to arXiv only.")

    # ── Step 3: CrossRef enrichment for SS papers missing ISSN ─────────────
    for paper in ss_papers:
        if not paper.issn and not paper.doi:
            enrich_with_crossref(paper)

    # ── Step 4: Q1 validation on SS papers ──────────────────────────────────
    _validate_papers(ss_papers)
    q1_papers = [p for p in ss_papers if p.is_q1]
    logger.info(f"[Module 1] Q1 validated: {len(q1_papers)} papers")

    # ── Step 5: Widen query if insufficient Q1 results ──────────────────────
    widened = False
    if len(q1_papers) < MIN_Q1_PAPERS and intent.sub_domain:
        logger.info(
            f"[Module 1] Only {len(q1_papers)} Q1 papers found. "
            f"Widening query from sub_domain to domain."
        )
        wide_query = intent.domain or intent.topic
        result.query_used = f"{query} → widened to: {wide_query}"
        widened = True

        try:
            wide_papers = fetch_from_semantic_scholar(
                query=wide_query,
                year_from=intent.year_from,
                year_to=intent.year_to,
                max_results=MAX_FETCH_RESULTS,
                api_key=ss_api_key,
            )
            for p in wide_papers:
                if not p.issn and not p.doi:
                    enrich_with_crossref(p)
            _validate_papers(wide_papers)
            ss_papers.extend(wide_papers)
            q1_papers = [p for p in ss_papers if p.is_q1]
            logger.info(f"[Module 1] After widening: {len(q1_papers)} Q1 papers")
        except Exception as e:
            logger.warning(f"[Module 1] Widened query also failed: {e}")

    # ── Step 6: arXiv fallback ───────────────────────────────────────────────
    # Always fetch arXiv — it catches recent preprints not yet in SS
    arxiv_papers: list[Paper] = []
    try:
        arxiv_papers = fetch_from_arxiv(
            query=intent.to_search_query(),
            year_from=intent.year_from,
            year_to=intent.year_to,
            max_results=30,
        )
        _validate_papers(arxiv_papers)  # marks them as "preprint"
        logger.info(f"[Module 1] arXiv: {len(arxiv_papers)} preprints")
    except Exception as e:
        logger.warning(f"[Module 1] arXiv fetch failed: {e}")

    # ── Step 7: Deduplicate across all sources ───────────────────────────────
    all_papers  = _deduplicate(ss_papers + arxiv_papers)
    q1_final    = [p for p in all_papers if p.is_q1 is True]
    non_q1      = [p for p in all_papers if p.is_q1 is not True]

    # ── Step 8: Store to Supabase ────────────────────────────────────────────
    if store and pipeline_id:
        _store_papers(pipeline_id, all_papers)

    # ── Step 9: Populate result ───────────────────────────────────────────────
    result.papers        = all_papers
    result.q1_papers     = q1_final
    result.arxiv_papers  = [p for p in non_q1 if p.source == "arxiv"]
    result.widened       = widened
    result.total_fetched = len(all_papers)
    result.total_q1      = len(q1_final)

    logger.info(f"[Module 1] Complete. {result.summary()}")
    return result
