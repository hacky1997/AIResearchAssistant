"""
api/pipeline_store.py

Supabase helpers for storing pipeline-specific data that doesn't
belong in the state machine (pipeline_state.py).

Covers:
  - Research intent (from Module 0)
  - Topic suggestions (inference path)
  - HITL decisions
  - Results source (HF / Drive)
  - Output file URLs
  - Pipeline metadata lookups
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

from api.schemas import TopicSuggestion
from core.models import InputSource, ResearchIntent, SpecificityLevel


def _get_supabase():
    from supabase import create_client
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])


# ---------------------------------------------------------------------------
# Research intent
# ---------------------------------------------------------------------------

def save_research_intent(pipeline_id: str, intent: ResearchIntent) -> None:
    db = _get_supabase()
    db.table("pipeline_intents").upsert({
        "pipeline_id": pipeline_id,
        "topic": intent.topic,
        "domain": intent.domain,
        "sub_domain": intent.sub_domain,
        "problem_statement": intent.problem_statement,
        "keywords": intent.keywords,
        "source": intent.source.value,
        "specificity": intent.specificity.value,
        "year_from": intent.year_from,
        "year_to": intent.year_to,
        "preferred_venues": intent.preferred_venues,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }, on_conflict="pipeline_id").execute()


def get_research_intent(pipeline_id: str) -> Optional[ResearchIntent]:
    db = _get_supabase()
    result = db.table("pipeline_intents").select("*").eq("pipeline_id", pipeline_id).execute()
    if not result.data:
        return None
    row = result.data[0]
    return ResearchIntent(
        topic=row["topic"],
        domain=row.get("domain"),
        sub_domain=row.get("sub_domain"),
        problem_statement=row.get("problem_statement"),
        keywords=row.get("keywords") or [],
        source=InputSource(row["source"]),
        specificity=SpecificityLevel(row["specificity"]),
        year_from=row["year_from"],
        year_to=row["year_to"],
        preferred_venues=row.get("preferred_venues") or [],
    )


# ---------------------------------------------------------------------------
# Topic suggestions (inference path)
# ---------------------------------------------------------------------------

def save_topic_suggestions(pipeline_id: str, suggestions: list[TopicSuggestion]) -> None:
    db = _get_supabase()
    db.table("pipeline_suggestions").upsert({
        "pipeline_id": pipeline_id,
        "suggestions": [s.model_dump() for s in suggestions],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }, on_conflict="pipeline_id").execute()


def get_pipeline_suggestions(pipeline_id: str) -> list[TopicSuggestion]:
    db = _get_supabase()
    result = db.table("pipeline_suggestions").select("suggestions").eq("pipeline_id", pipeline_id).execute()
    if not result.data:
        return []
    return [TopicSuggestion(**s) for s in result.data[0]["suggestions"]]


# ---------------------------------------------------------------------------
# Pipeline metadata
# ---------------------------------------------------------------------------

def get_pipeline_meta(pipeline_id: str) -> Optional[dict]:
    db = _get_supabase()
    result = db.table("pipelines").select("*").eq("pipeline_id", pipeline_id).execute()
    if not result.data:
        return None
    return result.data[0]


# ---------------------------------------------------------------------------
# HITL decision
# ---------------------------------------------------------------------------

def save_hitl_decision(
    pipeline_id: str,
    action: str,
    edited_latex: Optional[str],
    rejection_reason: Optional[str],
) -> None:
    db = _get_supabase()
    db.table("hitl_decisions").upsert({
        "pipeline_id": pipeline_id,
        "action": action,
        "edited_latex": edited_latex,
        "rejection_reason": rejection_reason,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, on_conflict="pipeline_id").execute()


def get_hitl_decision(pipeline_id: str) -> Optional[dict]:
    db = _get_supabase()
    result = db.table("hitl_decisions").select("*").eq("pipeline_id", pipeline_id).execute()
    return result.data[0] if result.data else None


# ---------------------------------------------------------------------------
# Results source
# ---------------------------------------------------------------------------

def save_results_source(
    pipeline_id: str,
    source: str,
    hf_repo_id: Optional[str],
    drive_folder_url: Optional[str],
) -> None:
    db = _get_supabase()
    db.table("pipeline_results_sources").upsert({
        "pipeline_id": pipeline_id,
        "source": source,
        "hf_repo_id": hf_repo_id,
        "drive_folder_url": drive_folder_url,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, on_conflict="pipeline_id").execute()


def get_results_source(pipeline_id: str) -> Optional[dict]:
    db = _get_supabase()
    result = db.table("pipeline_results_sources").select("*").eq("pipeline_id", pipeline_id).execute()
    return result.data[0] if result.data else None


# ---------------------------------------------------------------------------
# Output file URLs
# ---------------------------------------------------------------------------

def save_pipeline_outputs(pipeline_id: str, outputs: dict[str, Any]) -> None:
    """
    outputs = {
        "latex_url": "...", "pdf_url": "...", "notebook_url": "...",
        "ppt_url": "...", "summaries_url": "...", "gap_report_url": "...",
        "venue_list": [...], "expires_at": "..."
    }
    """
    db = _get_supabase()
    db.table("pipeline_outputs").upsert({
        "pipeline_id": pipeline_id,
        **outputs,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }, on_conflict="pipeline_id").execute()


def get_pipeline_outputs(pipeline_id: str) -> Optional[dict]:
    db = _get_supabase()
    result = db.table("pipeline_outputs").select("*").eq("pipeline_id", pipeline_id).execute()
    return result.data[0] if result.data else None
