"""
api/pipeline_runner.py

Full pipeline orchestrator.

This module contains the background task functions that FastAPI calls
when a pipeline is started. Each function is the authoritative sequence
for a pipeline stage — it calls the right module, updates pipeline state,
handles failures gracefully, and advances to the next stage.

The orchestration pattern:
  advance_stage(RUNNING)   → do work → advance_stage(COMPLETED)
  On any exception:        → fail_pipeline(error message)

Stage sequence:
  INPUT_GATEWAY      → Module 0
  LITERATURE_SEARCH  → Module 1
  Q1_VALIDATION      → (part of Module 1, surfaced separately for UX)
  SUMMARISATION      → Module 2
  VENUE_RANKING      → Module 4a
  GAP_ANALYSIS       → Module 3
  DATASET_FETCH      → Module 4b
  LATEX_DRAFT        → Module 5
  HITL_REVIEW        → pause (human approves/edits)
  EXPERIMENT_BUILD   → Module 6
  RESULTS_PARSE      → Module 7a (fetch) — pause for user input
  FINAL_PAPER        → Module 7b (write)
  PPT_GENERATION     → Module 8 (optional)

State persistence:
  All intermediate results are stored in Supabase at each stage.
  If the pipeline is interrupted, it can be resumed from the last
  completed stage by reloading state from Supabase.
"""

from __future__ import annotations

import logging
from typing import Optional

from api.pipeline_state import (
    PipelineStage,
    PipelineStatus,
    advance_stage,
    complete_pipeline,
    fail_pipeline,
    set_pipeline_waiting,
)
from api.pipeline_store import (
    get_pipeline_meta,
    get_research_intent,
    save_pipeline_outputs,
    save_research_intent,
    save_topic_suggestions,
)
from api.session import get_api_keys
from core.models import ResearchIntent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: load keys for a session
# ---------------------------------------------------------------------------

def _keys(session_id: str) -> dict:
    return get_api_keys(session_id)


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

async def run_module0(
    pipeline_id: str,
    session_id: str,
    raw_topic: Optional[str],
    domain_hint: Optional[str],
) -> Optional[ResearchIntent]:
    """Module 0 — Input Gateway."""
    try:
        advance_stage(pipeline_id, PipelineStage.INPUT_GATEWAY, PipelineStatus.RUNNING)

        from module0.gateway import run_input_gateway
        from openai import OpenAI

        keys   = _keys(session_id)
        client = OpenAI(api_key=keys["openai"])
        intent = run_input_gateway(client, raw_input=raw_topic, interactive=False)

        save_research_intent(pipeline_id, intent)
        advance_stage(
            pipeline_id, PipelineStage.INPUT_GATEWAY, PipelineStatus.COMPLETED,
            summary=f"Topic confirmed: {intent.topic}",
        )
        return intent

    except Exception as e:
        logger.error(f"[Pipeline {pipeline_id}] Module 0 failed: {e}")
        fail_pipeline(pipeline_id, f"Input gateway failed: {e}")
        return None


async def run_module1(
    pipeline_id: str,
    session_id: str,
    intent: ResearchIntent,
) -> Optional[object]:
    """Module 1 — Literature Search."""
    try:
        advance_stage(pipeline_id, PipelineStage.LITERATURE_SEARCH, PipelineStatus.RUNNING)

        from module1.agent import run_literature_search
        keys      = _keys(session_id)
        ss_key    = keys.get("semantic_scholar")
        literature = run_literature_search(
            intent,
            pipeline_id=pipeline_id,
            ss_api_key=ss_key,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.LITERATURE_SEARCH, PipelineStatus.COMPLETED,
            summary=f"{literature.total_q1} Q1 papers found ({literature.total_fetched} total)",
        )
        advance_stage(
            pipeline_id, PipelineStage.Q1_VALIDATION, PipelineStatus.COMPLETED,
            summary=f"{literature.total_q1} papers passed Q1 validation",
        )
        return literature

    except Exception as e:
        logger.error(f"[Pipeline {pipeline_id}] Module 1 failed: {e}")
        fail_pipeline(pipeline_id, f"Literature search failed: {e}")
        return None


async def run_module2(
    pipeline_id: str,
    session_id: str,
    literature,
) -> Optional[object]:
    """Module 2 — Feynman Summarisation."""
    try:
        advance_stage(pipeline_id, PipelineStage.SUMMARISATION, PipelineStatus.RUNNING)

        from module2.agent import run_summarisation_async
        keys = _keys(session_id)
        summ = await run_summarisation_async(
            literature=literature,
            openai_api_key=keys["openai"],
            pipeline_id=pipeline_id,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.SUMMARISATION, PipelineStatus.COMPLETED,
            summary=f"{summ.total_processed} papers summarised ({summ.total_failed} failed)",
        )
        return summ

    except Exception as e:
        logger.error(f"[Pipeline {pipeline_id}] Module 2 failed: {e}")
        fail_pipeline(pipeline_id, f"Summarisation failed: {e}")
        return None


async def run_module3_and_4(
    pipeline_id: str,
    session_id: str,
    intent: ResearchIntent,
    literature,
    summarisation,
) -> tuple[Optional[object], Optional[object], Optional[object]]:
    """Module 3 (Gap Analysis) + Module 4 (Venues + Datasets) — run sequentially."""
    keys = _keys(session_id)

    # ── Venue ranking (Module 4a) ────────────────────────────────────────────
    try:
        advance_stage(pipeline_id, PipelineStage.VENUE_RANKING, PipelineStatus.RUNNING)

        from module4.venue_agent import run_venue_ranking
        venue_result = run_venue_ranking(intent)

        advance_stage(
            pipeline_id, PipelineStage.VENUE_RANKING, PipelineStatus.COMPLETED,
            summary=f"Top venue: {venue_result.top_conference.name if venue_result.top_conference else 'N/A'}",
        )
    except Exception as e:
        logger.warning(f"[Pipeline {pipeline_id}] Venue ranking failed: {e}")
        venue_result = None
        advance_stage(
            pipeline_id, PipelineStage.VENUE_RANKING, PipelineStatus.FAILED,
            summary=str(e),
        )

    # ── Gap analysis (Module 3) ──────────────────────────────────────────────
    try:
        advance_stage(pipeline_id, PipelineStage.GAP_ANALYSIS, PipelineStatus.RUNNING)

        from module3.agent import run_gap_analysis
        gap_result = run_gap_analysis(
            literature=literature,
            summarisation=summarisation,
            anthropic_api_key=keys.get("anthropic"),
            openai_api_key=keys["openai"],
            pipeline_id=pipeline_id,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.GAP_ANALYSIS, PipelineStatus.COMPLETED,
            summary=f"{len(gap_result.gaps)} gaps identified",
        )
    except Exception as e:
        logger.error(f"[Pipeline {pipeline_id}] Gap analysis failed: {e}")
        fail_pipeline(pipeline_id, f"Gap analysis failed: {e}")
        return None, None, venue_result

    # ── Dataset fetch (Module 4b) ─────────────────────────────────────────────
    try:
        advance_stage(pipeline_id, PipelineStage.DATASET_FETCH, PipelineStatus.RUNNING)

        from module4.dataset_agent import run_dataset_fetch
        hf_token     = keys.get("huggingface")
        dataset_result = run_dataset_fetch(
            intent=intent,
            gap_result=gap_result,
            hf_token=hf_token,
            pipeline_id=pipeline_id,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.DATASET_FETCH, PipelineStatus.COMPLETED,
            summary=f"{len(dataset_result.datasets)} permissive datasets found",
        )
    except Exception as e:
        logger.warning(f"[Pipeline {pipeline_id}] Dataset fetch failed: {e}")
        dataset_result = None
        advance_stage(
            pipeline_id, PipelineStage.DATASET_FETCH, PipelineStatus.FAILED,
            summary=str(e),
        )

    return gap_result, dataset_result, venue_result


async def run_module5(
    pipeline_id: str,
    session_id: str,
    intent: ResearchIntent,
    literature,
    summarisation,
    gap_result,
    dataset_result,
    template_path: Optional[str] = None,
) -> Optional[object]:
    """Module 5 — LaTeX Draft."""
    try:
        advance_stage(pipeline_id, PipelineStage.LATEX_DRAFT, PipelineStatus.RUNNING)

        from module5.agent import run_latex_draft
        from module4.dataset_agent import DatasetFetchResult

        keys  = _keys(session_id)
        draft = run_latex_draft(
            intent=intent,
            literature=literature,
            summarisation=summarisation,
            gap_result=gap_result,
            dataset_result=dataset_result or DatasetFetchResult(topic=intent.topic),
            openai_api_key=keys["openai"],
            template_path=template_path,
            pipeline_id=pipeline_id,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.LATEX_DRAFT, PipelineStatus.COMPLETED,
            summary=f"Draft v1: {draft.filename}",
        )
        set_pipeline_waiting(pipeline_id, PipelineStage.HITL_REVIEW)
        return draft

    except Exception as e:
        logger.error(f"[Pipeline {pipeline_id}] Module 5 failed: {e}")
        fail_pipeline(pipeline_id, f"LaTeX draft failed: {e}")
        return None


async def run_module6(
    pipeline_id: str,
    intent: ResearchIntent,
    gap_result,
    dataset_result,
    draft,
) -> Optional[object]:
    """Module 6 — Experiment Notebook."""
    try:
        advance_stage(pipeline_id, PipelineStage.EXPERIMENT_BUILD, PipelineStatus.RUNNING)

        from module6.agent import run_notebook_builder
        from module4.dataset_agent import DatasetFetchResult

        notebook = run_notebook_builder(
            intent=intent,
            gap_result=gap_result,
            dataset_result=dataset_result or DatasetFetchResult(topic=intent.topic),
            draft_result=draft,
            pipeline_id=pipeline_id,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.EXPERIMENT_BUILD, PipelineStatus.COMPLETED,
            summary=f"Notebook: {notebook.filename} ({notebook.cell_count} cells)",
        )
        set_pipeline_waiting(pipeline_id, PipelineStage.RESULTS_PARSE)
        return notebook

    except Exception as e:
        logger.error(f"[Pipeline {pipeline_id}] Module 6 failed: {e}")
        fail_pipeline(pipeline_id, f"Notebook build failed: {e}")
        return None


async def run_module7(
    pipeline_id: str,
    session_id: str,
    intent: ResearchIntent,
    draft,
    gap_result,
    source: str,
    hf_repo_id: Optional[str],
    drive_url: Optional[str],
    dataset_name: str,
    generate_ppt: bool,
) -> Optional[object]:
    """Module 7 — Results Parser + Final Paper."""
    try:
        advance_stage(pipeline_id, PipelineStage.RESULTS_PARSE, PipelineStatus.RUNNING)

        from module7.fetcher import fetch_results
        from module7.writer import run_final_paper_writer
        keys = _keys(session_id)

        # Fetch results
        fetched = fetch_results(
            source=source,
            hf_repo_id=hf_repo_id,
            drive_url=drive_url,
            hf_token=keys.get("huggingface"),
            method_name=draft.method_name if draft else "",
        )

        advance_stage(
            pipeline_id, PipelineStage.RESULTS_PARSE, PipelineStatus.COMPLETED,
            summary=f"{len(fetched.results)} models parsed | best: {fetched.best_model.model if fetched.best_model else 'N/A'}",
        )

        # Write final paper
        advance_stage(pipeline_id, PipelineStage.FINAL_PAPER, PipelineStatus.RUNNING)

        final = run_final_paper_writer(
            intent=intent,
            draft=draft,
            fetched=fetched,
            gap_result=gap_result,
            openai_api_key=keys["openai"],
            dataset_name=dataset_name,
            pipeline_id=pipeline_id,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.FINAL_PAPER, PipelineStatus.COMPLETED,
            summary=f"Final paper: {final.filename}",
        )

        # PPT (optional)
        if generate_ppt:
            await run_module8(pipeline_id, session_id, final, gap_result, fetched)
        else:
            complete_pipeline(pipeline_id)

        return final

    except Exception as e:
        logger.error(f"[Pipeline {pipeline_id}] Module 7 failed: {e}")
        fail_pipeline(pipeline_id, f"Results/final paper failed: {e}")
        return None


async def run_module8(
    pipeline_id: str,
    session_id: str,
    final_paper,
    gap_result,
    fetched,
) -> None:
    """Module 8 — PPT Generation (optional)."""
    try:
        advance_stage(pipeline_id, PipelineStage.PPT_GENERATION, PipelineStatus.RUNNING)

        from module8.ppt_agent import run_ppt_generator
        keys = _keys(session_id)

        ppt = run_ppt_generator(
            final_paper=final_paper,
            gap_result=gap_result,
            fetched=fetched,
            openai_api_key=keys["openai"],
            pipeline_id=pipeline_id,
            store=True,
        )

        advance_stage(
            pipeline_id, PipelineStage.PPT_GENERATION, PipelineStatus.COMPLETED,
            summary=f"PPT: {ppt.filename} ({ppt.slide_count} slides)",
        )
        complete_pipeline(pipeline_id)

    except Exception as e:
        logger.warning(f"[Pipeline {pipeline_id}] Module 8 failed (non-fatal): {e}")
        # PPT failure is non-fatal — the paper is done
        advance_stage(
            pipeline_id, PipelineStage.PPT_GENERATION, PipelineStatus.FAILED,
            summary=str(e),
        )
        complete_pipeline(pipeline_id)


# ---------------------------------------------------------------------------
# Full pipeline entry point
# ---------------------------------------------------------------------------

async def run_full_pipeline(
    pipeline_id: str,
    session_id: str,
    topic: Optional[str],
    domain_hint: Optional[str],
    generate_ppt: bool,
    template_path: Optional[str] = None,
) -> None:
    """
    Runs the complete pipeline from Module 0 through Module 8.
    Called as a FastAPI BackgroundTask.
    Each module's result is stored in Supabase before proceeding.
    If any critical module fails, the pipeline halts.
    Non-critical modules (venue, PPT) log warnings and continue.
    """
    logger.info(f"[Pipeline {pipeline_id}] Starting full pipeline")

    # Module 0: Input gateway
    intent = await run_module0(pipeline_id, session_id, topic, domain_hint)
    if not intent:
        return

    # Module 1: Literature search
    literature = await run_module1(pipeline_id, session_id, intent)
    if not literature:
        return

    # Module 2: Summarisation
    summarisation = await run_module2(pipeline_id, session_id, literature)
    if not summarisation:
        return

    # Module 3+4: Gap analysis, venues, datasets
    gap_result, dataset_result, venue_result = await run_module3_and_4(
        pipeline_id, session_id, intent, literature, summarisation
    )
    if not gap_result:
        return

    # Module 5: LaTeX draft
    draft = await run_module5(
        pipeline_id, session_id, intent, literature,
        summarisation, gap_result, dataset_result, template_path,
    )
    if not draft:
        return

    # Pipeline pauses here for HITL review.
    # Resumed by POST /pipeline/{id}/hitl-review → continue_post_hitl()


async def continue_post_hitl(
    pipeline_id: str,
    session_id: str,
    generate_ppt: bool,
) -> None:
    """
    Resumes pipeline after HITL review.
    Reloads state from Supabase, continues from Module 6.
    """
    logger.info(f"[Pipeline {pipeline_id}] Resuming after HITL")

    # Reload all state from Supabase
    meta   = get_pipeline_meta(pipeline_id)
    intent = get_research_intent(pipeline_id)
    if not intent:
        fail_pipeline(pipeline_id, "Research intent not found — cannot resume.")
        return

    # Reload intermediate results
    from api.pipeline_state import get_pipeline_status
    status = get_pipeline_status(pipeline_id)

    # We need gap_result and dataset_result from Supabase
    # These are loaded lazily from the DB by their respective store functions
    try:
        from supabase import create_client
        import os
        db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

        # Reload draft
        draft_row = (
            db.table("latex_drafts")
            .select("*")
            .eq("pipeline_id", pipeline_id)
            .eq("version", 1)
            .execute()
        )

        if not draft_row.data:
            fail_pipeline(pipeline_id, "Draft not found — cannot continue.")
            return

        from module5.agent import LatexDraftResult, SectionDraft
        d = draft_row.data[0]

        # Reconstruct minimal LatexDraftResult from stored data
        draft = LatexDraftResult(
            pipeline_id=pipeline_id,
            topic=intent.topic,
            tex_content="",   # will be fetched from storage if needed
            bib_content="",
            sections={},
            method_name=meta.get("method_name", "ProposedMethod") if meta else "ProposedMethod",
            method_hint="",
            filename=d["filename"],
            storage_path=d["storage_path"],
        )

        # Reload gap_result skeleton
        gap_data = (
            db.table("gap_analysis")
            .select("*")
            .eq("pipeline_id", pipeline_id)
            .execute()
        )

        gap_result = None
        if gap_data.data:
            from module3.agent import GapAnalysisResult, Gap
            gap_result = GapAnalysisResult(topic=intent.topic)
            raw_gaps = gap_data.data[0].get("gaps", [])
            gap_result.gaps = [Gap(**g) for g in raw_gaps]

        # Reload dataset_result skeleton
        from module4.dataset_agent import DatasetFetchResult
        dataset_result = DatasetFetchResult(topic=intent.topic)
        dataset_rows = (
            db.table("datasets")
            .select("*")
            .eq("pipeline_id", pipeline_id)
            .execute()
        )
        if dataset_rows.data:
            from module4.dataset_agent import Dataset
            dataset_result.datasets = [
                Dataset(
                    name=r["name"], source=r["source"],
                    url=r.get("url", ""), description=r.get("description", ""),
                    licence=r.get("licence"), licence_ok=bool(r.get("licence")),
                    year=r.get("year"), size_mb=r.get("size_mb"),
                    citation_doi=r.get("citation_doi"), citation_title=None,
                )
                for r in dataset_rows.data
            ]

    except Exception as e:
        fail_pipeline(pipeline_id, f"State reload failed: {e}")
        return

    # Module 6: Experiment notebook
    notebook = await run_module6(
        pipeline_id, intent, gap_result, dataset_result, draft
    )
    # Pipeline pauses again at RESULTS_PARSE for user to share results
