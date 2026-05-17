"""
api/pipeline_state.py

Pipeline state tracking.

Each pipeline has a row in Supabase `pipelines` table and a Redis key
for fast status polling. The frontend polls /pipeline/{id}/status every
3 seconds — this must be fast, hence Redis as primary.

Stage transitions are append-only. We never update a stage row —
we insert a new one. This gives us a full audit trail.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Optional

import redis

from api.schemas import PipelineStage, PipelineStatus, StageResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_redis() -> redis.Redis:
    url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    return redis.from_url(url, decode_responses=True)


def _get_supabase():
    from supabase import create_client
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Stage order — used to compute progress_pct
STAGE_ORDER = [
    PipelineStage.INPUT_GATEWAY,
    PipelineStage.LITERATURE_SEARCH,
    PipelineStage.Q1_VALIDATION,
    PipelineStage.SUMMARISATION,
    PipelineStage.VENUE_RANKING,
    PipelineStage.GAP_ANALYSIS,
    PipelineStage.DATASET_FETCH,
    PipelineStage.LATEX_DRAFT,
    PipelineStage.HITL_REVIEW,
    PipelineStage.EXPERIMENT_BUILD,
    PipelineStage.RESULTS_PARSE,
    PipelineStage.FINAL_PAPER,
    PipelineStage.PPT_GENERATION,
]


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def create_pipeline(session_id: str, generate_ppt: bool = False) -> str:
    """Creates a pipeline record. Returns pipeline_id."""
    pipeline_id = str(uuid.uuid4())
    now = _now()

    db = _get_supabase()
    db.table("pipelines").insert({
        "pipeline_id": pipeline_id,
        "session_id": session_id,
        "status": PipelineStatus.PENDING.value,
        "current_stage": PipelineStage.INPUT_GATEWAY.value,
        "generate_ppt": generate_ppt,
        "created_at": now,
        "updated_at": now,
    }).execute()

    # Fast status in Redis — TTL 24 hours
    r = _get_redis()
    r.setex(
        f"pipeline:{pipeline_id}:status",
        86400,
        PipelineStatus.PENDING.value,
    )
    r.setex(
        f"pipeline:{pipeline_id}:stage",
        86400,
        PipelineStage.INPUT_GATEWAY.value,
    )

    return pipeline_id


def advance_stage(
    pipeline_id: str,
    stage: PipelineStage,
    status: PipelineStatus = PipelineStatus.RUNNING,
    summary: Optional[str] = None,
) -> None:
    """
    Mark a stage as started or completed. Call this:
      - When a stage begins: advance_stage(id, stage, RUNNING)
      - When it ends:        advance_stage(id, stage, COMPLETED, summary="...")
      - On failure:          advance_stage(id, stage, FAILED, summary="error detail")
    """
    now = _now()
    db = _get_supabase()

    # Upsert stage result row
    db.table("pipeline_stages").upsert({
        "pipeline_id": pipeline_id,
        "stage": stage.value,
        "status": status.value,
        "summary": summary,
        "updated_at": now,
    }, on_conflict="pipeline_id,stage").execute()

    # Update parent pipeline row
    pipeline_status = (
        PipelineStatus.RUNNING if status == PipelineStatus.RUNNING
        else status
    )
    db.table("pipelines").update({
        "status": pipeline_status.value,
        "current_stage": stage.value,
        "updated_at": now,
    }).eq("pipeline_id", pipeline_id).execute()

    # Update Redis
    r = _get_redis()
    r.setex(f"pipeline:{pipeline_id}:status", 86400, pipeline_status.value)
    r.setex(f"pipeline:{pipeline_id}:stage",  86400, stage.value)


def set_pipeline_waiting(pipeline_id: str, stage: PipelineStage) -> None:
    """Pause pipeline at a HITL checkpoint."""
    advance_stage(pipeline_id, stage, PipelineStatus.WAITING, "Waiting for human review.")


def complete_pipeline(pipeline_id: str) -> None:
    now = _now()
    db = _get_supabase()
    db.table("pipelines").update({
        "status": PipelineStatus.COMPLETED.value,
        "updated_at": now,
    }).eq("pipeline_id", pipeline_id).execute()

    r = _get_redis()
    r.setex(f"pipeline:{pipeline_id}:status", 86400, PipelineStatus.COMPLETED.value)


def fail_pipeline(pipeline_id: str, error: str) -> None:
    now = _now()
    db = _get_supabase()
    db.table("pipelines").update({
        "status": PipelineStatus.FAILED.value,
        "error": error,
        "updated_at": now,
    }).eq("pipeline_id", pipeline_id).execute()

    r = _get_redis()
    r.setex(f"pipeline:{pipeline_id}:status", 86400, PipelineStatus.FAILED.value)


def get_pipeline_status(pipeline_id: str) -> dict:
    """
    Returns full pipeline status. Redis for speed, Supabase for stage detail.
    Called by the polling endpoint — must be fast.
    """
    r = _get_redis()

    # Fast path — Redis has current status and stage
    cached_status = r.get(f"pipeline:{pipeline_id}:status")
    cached_stage  = r.get(f"pipeline:{pipeline_id}:stage")

    db = _get_supabase()

    # Get pipeline metadata
    pipe_result = db.table("pipelines").select("*").eq("pipeline_id", pipeline_id).execute()
    if not pipe_result.data:
        raise ValueError(f"Pipeline '{pipeline_id}' not found.")
    pipe = pipe_result.data[0]

    # Get all stage results
    stages_result = db.table("pipeline_stages").select("*").eq("pipeline_id", pipeline_id).execute()
    stages = stages_result.data or []

    # Build StageResult list
    stage_map = {s["stage"]: s for s in stages}
    stage_results = []
    for s in STAGE_ORDER:
        row = stage_map.get(s.value)
        if row:
            stage_results.append(StageResult(
                stage=PipelineStage(row["stage"]),
                status=PipelineStatus(row["status"]),
                started_at=row.get("created_at"),
                completed_at=row.get("updated_at") if row["status"] == "completed" else None,
                summary=row.get("summary"),
                error=row.get("error"),
            ))

    # Compute progress percentage
    completed_count = sum(
        1 for s in stage_results if s.status == PipelineStatus.COMPLETED
    )
    total_stages = len(STAGE_ORDER) - (0 if pipe.get("generate_ppt") else 1)
    progress_pct = int((completed_count / total_stages) * 100)

    return {
        "pipeline_id": pipeline_id,
        "status": cached_status or pipe["status"],
        "current_stage": cached_stage or pipe["current_stage"],
        "progress_pct": progress_pct,
        "stages": stage_results,
        "created_at": pipe["created_at"],
        "updated_at": pipe["updated_at"],
    }
