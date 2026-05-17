"""
api/main.py

FastAPI application — the HTTP interface for the research assistant.

Endpoints:
  POST /session                        — create session, store encrypted keys
  GET  /session/{id}                   — check session is alive
  DELETE /session/{id}                 — destroy session + keys

  POST /pipeline                       — start a new research pipeline
  GET  /pipeline/{id}/status           — poll pipeline progress (frontend polls every 3s)
  GET  /pipeline/{id}/suggestions      — get topic suggestions (Module 0 inference path)
  POST /pipeline/{id}/confirm-topic    — confirm or provide topic after suggestions
  POST /pipeline/{id}/hitl-review      — submit human review of LaTeX draft
  POST /pipeline/{id}/results          — upload experiment results (HF or Drive)
  GET  /pipeline/{id}/outputs          — get signed download URLs for all outputs

  GET  /health                         — Railway health check
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    ErrorResponse,
    HITLReviewRequest,
    HITLReviewResponse,
    PipelineOutputsResponse,
    PipelineStartRequest,
    PipelineStartResponse,
    PipelineStatus,
    PipelineStage,
    PipelineStatusResponse,
    ResultsUploadRequest,
    ResultsUploadResponse,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionStatusResponse,
    TopicConfirmRequest,
    TopicSuggestionsResponse,
)
from api.session import (
    create_session,
    delete_session,
    get_session,
    increment_pipeline_count,
    session_exists,
)
from api.pipeline_state import (
    create_pipeline,
    get_pipeline_status,
    set_pipeline_waiting,
    advance_stage,
    fail_pipeline,
)


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks."""
    from core.logging_config import setup_logging
    setup_logging()
    yield


app = FastAPI(
    title="AI Research Assistant API",
    description="Production-level research pipeline — Module 0 through Module 11.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — allow Vercel frontend
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,https://your-app.vercel.app"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(error="Bad request", detail=str(exc)).model_dump(),
    )

@app.exception_handler(Exception)
async def generic_error_handler(request, exc):
    # Log the full error server-side but don't expose internals to client
    print(f"[error] {type(exc).__name__}: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(error="Internal server error", detail=None).model_dump(),
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Railway calls this to verify the container is alive."""
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/metrics/summary")
async def metrics_summary():
    """Pipeline counts + Redis/Supabase health. Poll for monitoring."""
    from api.metrics import get_metrics_summary
    return get_metrics_summary()


# ---------------------------------------------------------------------------
# Session endpoints
# ---------------------------------------------------------------------------

@app.post("/session", response_model=SessionCreateResponse, status_code=201)
async def create_new_session(body: SessionCreateRequest):
    """
    Creates a session and stores encrypted API keys.
    Keys are never echoed back in any response.
    """
    session_id = create_session(
        openai_api_key=body.openai_api_key,
        anthropic_api_key=body.anthropic_api_key,
        mistral_api_key=body.mistral_api_key,
    )
    return SessionCreateResponse(
        session_id=session_id,
        created_at=datetime.now(timezone.utc),
    )


@app.get("/session/{session_id}", response_model=SessionStatusResponse)
async def get_session_status(session_id: str):
    if not session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    data = get_session(session_id)
    return SessionStatusResponse(
        session_id=session_id,
        active=True,
        pipeline_count=data.pipeline_count,
        created_at=datetime.fromisoformat(data.created_at),
    )


@app.delete("/session/{session_id}", status_code=204)
async def destroy_session(session_id: str):
    """Destroys session and all encrypted keys. Irreversible."""
    if not session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    delete_session(session_id)


# ---------------------------------------------------------------------------
# Pipeline endpoints
# ---------------------------------------------------------------------------

@app.post("/pipeline", response_model=PipelineStartResponse, status_code=201)
async def start_pipeline(body: PipelineStartRequest, background_tasks: BackgroundTasks):
    """
    Starts a new research pipeline.
    - If topic is provided: validates and begins immediately.
    - If topic is omitted: pipeline pauses at INPUT_GATEWAY for topic selection.
    """
    if not session_exists(body.session_id):
        raise HTTPException(status_code=404, detail="Session not found or expired.")

    pipeline_id = create_pipeline(body.session_id, generate_ppt=body.generate_ppt)
    increment_pipeline_count(body.session_id)

    if body.topic:
        # Topic provided — run Module 0 validation in background, then proceed
        background_tasks.add_task(
            _run_pipeline_with_topic,
            pipeline_id=pipeline_id,
            session_id=body.session_id,
            topic=body.topic,
            domain_hint=body.domain_hint,
            preferred_venues=body.preferred_venues,
            generate_ppt=body.generate_ppt,
        )
        message = "Pipeline started. Topic validation in progress."
        stage = PipelineStage.INPUT_GATEWAY
    else:
        # No topic — pause for suggestions
        background_tasks.add_task(
            _run_topic_inference,
            pipeline_id=pipeline_id,
            session_id=body.session_id,
            domain_hint=body.domain_hint,
        )
        message = "Generating topic suggestions. Poll /pipeline/{id}/suggestions."
        stage = PipelineStage.INPUT_GATEWAY

    return PipelineStartResponse(
        pipeline_id=pipeline_id,
        session_id=body.session_id,
        status=PipelineStatus.RUNNING,
        current_stage=stage,
        message=message,
    )


@app.get("/pipeline/{pipeline_id}/status", response_model=PipelineStatusResponse)
async def poll_pipeline_status(pipeline_id: str):
    """
    Frontend polls this every 3 seconds to update the progress UI.
    Redis-first for fast response.
    """
    try:
        data = get_pipeline_status(pipeline_id)
        return PipelineStatusResponse(**data)
    except ValueError:
        raise HTTPException(status_code=404, detail="Pipeline not found.")


@app.get("/pipeline/{pipeline_id}/suggestions", response_model=TopicSuggestionsResponse)
async def get_topic_suggestions(pipeline_id: str):
    """
    Returns topic suggestions generated by Module 0 inference agent.
    Only valid when pipeline status is WAITING at INPUT_GATEWAY stage.
    """
    from api.pipeline_store import get_pipeline_suggestions  # lazy import

    suggestions = get_pipeline_suggestions(pipeline_id)
    if not suggestions:
        raise HTTPException(
            status_code=404,
            detail="No suggestions found. Pipeline may not be at the inference stage."
        )
    return TopicSuggestionsResponse(pipeline_id=pipeline_id, suggestions=suggestions)


@app.post("/pipeline/{pipeline_id}/confirm-topic", response_model=PipelineStartResponse)
async def confirm_topic(pipeline_id: str, body: TopicConfirmRequest, background_tasks: BackgroundTasks):
    """
    User confirms a suggested topic or provides their own.
    Resumes the pipeline from the literature search stage.
    """
    if body.selected_index is None and not body.custom_topic:
        raise HTTPException(
            status_code=400,
            detail="Provide either selected_index or custom_topic."
        )

    from api.pipeline_store import get_pipeline_suggestions, get_pipeline_meta

    meta = get_pipeline_meta(pipeline_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Pipeline not found.")

    topic = body.custom_topic
    if body.selected_index is not None:
        suggestions = get_pipeline_suggestions(pipeline_id)
        if body.selected_index >= len(suggestions):
            raise HTTPException(status_code=400, detail="Invalid suggestion index.")
        topic = suggestions[body.selected_index].topic

    background_tasks.add_task(
        _continue_pipeline_from_topic,
        pipeline_id=pipeline_id,
        session_id=meta["session_id"],
        topic=topic,
        generate_ppt=meta.get("generate_ppt", False),
    )

    return PipelineStartResponse(
        pipeline_id=pipeline_id,
        session_id=meta["session_id"],
        status=PipelineStatus.RUNNING,
        current_stage=PipelineStage.LITERATURE_SEARCH,
        message=f"Topic confirmed: '{topic}'. Literature search starting.",
    )


@app.post("/pipeline/{pipeline_id}/hitl-review", response_model=HITLReviewResponse)
async def submit_hitl_review(
    pipeline_id: str,
    body: HITLReviewRequest,
    background_tasks: BackgroundTasks,
):
    """
    Human submits their review of the LaTeX draft.
    - approve: pipeline continues to experiment notebook build
    - edit: edited LaTeX is stored, pipeline continues
    - reject: pipeline halts, user must start a new pipeline
    """
    from api.pipeline_store import save_hitl_decision

    save_hitl_decision(pipeline_id, body.action, body.edited_latex, body.rejection_reason)

    if body.action == "reject":
        fail_pipeline(pipeline_id, f"Rejected by user: {body.rejection_reason or 'no reason given'}")
        return HITLReviewResponse(
            pipeline_id=pipeline_id,
            action_recorded="reject",
            next_stage=PipelineStage.HITL_REVIEW,
            message="Pipeline stopped. Start a new pipeline to try again.",
        )

    # approve or edit — continue
    from api.pipeline_store import get_pipeline_meta
    meta = get_pipeline_meta(pipeline_id)
    background_tasks.add_task(
        _continue_pipeline_post_hitl,
        pipeline_id=pipeline_id,
        session_id=meta["session_id"],
        generate_ppt=meta.get("generate_ppt", False),
    )

    return HITLReviewResponse(
        pipeline_id=pipeline_id,
        action_recorded=body.action,
        next_stage=PipelineStage.EXPERIMENT_BUILD,
        message="Review recorded. Building experiment notebook.",
    )


@app.post("/pipeline/{pipeline_id}/results", response_model=ResultsUploadResponse)
async def upload_results(
    pipeline_id: str,
    body: ResultsUploadRequest,
    background_tasks: BackgroundTasks,
):
    """
    User provides experiment result location (HF repo or Drive folder).
    Pipeline fetches, parses JSON results, then writes the final paper.
    """
    from api.pipeline_store import save_results_source, get_pipeline_meta

    save_results_source(pipeline_id, body.source, body.hf_repo_id, body.drive_folder_url)
    meta = get_pipeline_meta(pipeline_id)

    background_tasks.add_task(
        _run_results_and_final_paper,
        pipeline_id=pipeline_id,
        session_id=meta["session_id"],
        generate_ppt=meta.get("generate_ppt", False),
    )

    # Return immediately — parsing happens in background
    # Actual metrics will be in /outputs once FINAL_PAPER stage completes
    return ResultsUploadResponse(
        pipeline_id=pipeline_id,
        files_found=[],
        metrics_parsed={},
        message="Result source saved. Parsing in background — poll /status.",
    )


@app.get("/pipeline/{pipeline_id}/outputs", response_model=PipelineOutputsResponse)
async def get_outputs(pipeline_id: str):
    """
    Returns signed download URLs for all pipeline outputs.
    Only valid once status == COMPLETED.
    URLs expire after 24 hours.
    """
    from api.pipeline_store import get_pipeline_outputs

    data = get_pipeline_status(pipeline_id)
    if data["status"] != PipelineStatus.COMPLETED.value:
        raise HTTPException(
            status_code=400,
            detail=f"Pipeline not yet complete. Current status: {data['status']}",
        )

    outputs = get_pipeline_outputs(pipeline_id)
    if not outputs:
        raise HTTPException(status_code=404, detail="Outputs not found.")

    return PipelineOutputsResponse(**outputs)


# ---------------------------------------------------------------------------
# Background task runners
# These are thin orchestrators — they call module functions and update state.
# Each module is imported lazily so startup is fast.
# ---------------------------------------------------------------------------

async def _run_pipeline_with_topic(
    pipeline_id: str,
    session_id: str,
    topic: str,
    domain_hint: str | None,
    preferred_venues: list[str],
    generate_ppt: bool,
):
    """Full pipeline when topic is provided upfront."""
    from api.pipeline_runner import run_full_pipeline
    await run_full_pipeline(
        pipeline_id=pipeline_id,
        session_id=session_id,
        topic=topic,
        domain_hint=domain_hint,
        generate_ppt=generate_ppt,
    )


async def _run_topic_inference(pipeline_id: str, session_id: str, domain_hint: str | None):
    """Runs Module 0 inference and stores suggestions for the suggestions endpoint."""
    try:
        from api.session import get_api_keys
        from api.pipeline_store import save_topic_suggestions
        from module0.gateway import _infer_topics
        from api.schemas import TopicSuggestion
        from openai import OpenAI

        advance_stage(pipeline_id, PipelineStage.INPUT_GATEWAY, PipelineStatus.RUNNING)

        keys   = get_api_keys(session_id)
        client = OpenAI(api_key=keys["openai"])

        raw_suggestions = _infer_topics(client, domain_hint)
        suggestions     = [
            TopicSuggestion(index=i, **s)
            for i, s in enumerate(raw_suggestions)
        ]
        save_topic_suggestions(pipeline_id, suggestions)
        set_pipeline_waiting(pipeline_id, PipelineStage.INPUT_GATEWAY)

    except Exception as e:
        fail_pipeline(pipeline_id, str(e))
        raise


async def _continue_pipeline_from_topic(
    pipeline_id: str, session_id: str, topic: str, generate_ppt: bool
):
    from api.pipeline_runner import run_full_pipeline
    await run_full_pipeline(
        pipeline_id=pipeline_id,
        session_id=session_id,
        topic=topic,
        domain_hint=None,
        generate_ppt=generate_ppt,
    )


async def _continue_pipeline_post_hitl(
    pipeline_id: str, session_id: str, generate_ppt: bool
):
    from api.pipeline_runner import continue_post_hitl
    await continue_post_hitl(
        pipeline_id=pipeline_id,
        session_id=session_id,
        generate_ppt=generate_ppt,
    )


async def _run_results_and_final_paper(
    pipeline_id: str, session_id: str, generate_ppt: bool
):
    """Fetches results source from DB and runs Module 7."""
    from api.pipeline_store import get_results_source, get_research_intent
    from api.pipeline_runner import run_module7

    meta    = get_results_source(pipeline_id)
    intent  = get_research_intent(pipeline_id)
    if not meta or not intent:
        fail_pipeline(pipeline_id, "Missing results source or research intent.")
        return

    # Reload draft from DB
    try:
        from supabase import create_client
        import os
        db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
        draft_row = (
            db.table("latex_drafts")
            .select("*").eq("pipeline_id", pipeline_id).eq("version", 1)
            .execute()
        )
        from module5.agent import LatexDraftResult
        d = draft_row.data[0] if draft_row.data else {}
        draft = LatexDraftResult(
            pipeline_id=pipeline_id,
            topic=intent.topic,
            tex_content="",
            bib_content="",
            sections={},
            method_name=d.get("method_name", "ProposedMethod"),
            method_hint="",
            filename=d.get("filename", ""),
        )
    except Exception as e:
        fail_pipeline(pipeline_id, f"Draft reload failed: {e}")
        return

    await run_module7(
        pipeline_id=pipeline_id,
        session_id=session_id,
        intent=intent,
        draft=draft,
        gap_result=None,
        source=meta["source"],
        hf_repo_id=meta.get("hf_repo_id"),
        drive_url=meta.get("drive_folder_url"),
        dataset_name="the dataset",
        generate_ppt=generate_ppt,
    )
