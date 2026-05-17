"""
module3/agent.py

Gap & Limitation Analysis Agent — Module 3.

Input:  LiteratureResult (Module 1) + SummarisationResult (Module 2)
Output: GapAnalysisResult with ranked gaps, paper rationale, and .md report

Pipeline:
  1. Build paper input from Q1 papers + their Feynman summaries
  2. Run paper selection rationale — decides which papers are directly
     comparable and groups them into methodological clusters
  3. Run gap extraction per cluster — finds specific, evidenced gaps
  4. Run gap ranking — prioritises by evidence × tractability × novelty
  5. Render markdown gap report
  6. Store to Supabase

Design decisions:
  - Claude Sonnet is used here, not GPT-4o-mini. Gap analysis requires
    comparative reasoning across multiple documents. Claude handles
    multi-document synthesis better than GPT-4o-mini at this task.
  - If Anthropic key is unavailable, falls back to GPT-4o (not mini).
  - All three LLM calls are sequential (not concurrent) because each
    depends on the output of the previous one.
  - A gap is rejected if it has zero evidence citations — this prevents
    the LLM from generating plausible-sounding but unsupported gaps.
  - Max 12 gaps total — beyond that the report becomes unusable.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from module1.agent import LiteratureResult
from module1.fetcher import Paper
from module2.agent import SummarisationResult, PaperSummary
from module3.prompts import (
    gap_extraction_prompt,
    gap_ranking_prompt,
    gap_report_md_template,
    paper_selection_rationale_prompt,
)

logger = logging.getLogger(__name__)

MAX_GAPS       = 12
MAX_PAPERS_IN  = 30    # truncate input if more — context window limit


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------

@dataclass
class Gap:
    id:                  str
    title:               str
    description:         str
    evidence:            list[str]    # paper IDs e.g. ["P1", "P3"]
    cluster_affected:    str
    gap_type:            str          # evaluation|method|dataset|reproducibility|generalisation
    tractability:        str          # high|medium|low
    tractability_reason: str
    suggested_experiment: str
    rank:                int   = 0
    priority_score:      float = 0.0
    priority_reason:     str   = ""

    def to_dict(self) -> dict:
        return {
            "id":                   self.id,
            "title":                self.title,
            "description":          self.description,
            "evidence":             self.evidence,
            "cluster_affected":     self.cluster_affected,
            "gap_type":             self.gap_type,
            "tractability":         self.tractability,
            "tractability_reason":  self.tractability_reason,
            "suggested_experiment": self.suggested_experiment,
            "rank":                 self.rank,
            "priority_score":       self.priority_score,
            "priority_reason":      self.priority_reason,
        }


@dataclass
class GapAnalysisResult:
    topic:              str
    gaps:               list[Gap]           = field(default_factory=list)
    included_papers:    list[dict]          = field(default_factory=list)
    excluded_papers:    list[dict]          = field(default_factory=list)
    clusters:           dict[str, list[str]] = field(default_factory=dict)
    recommended_focus:  str                 = ""
    report_md:          str                 = ""
    error:              Optional[str]       = None

    def top_gaps(self, n: int = 3) -> list[Gap]:
        return sorted(self.gaps, key=lambda g: g.rank)[:n]

    def summary_report(self) -> str:
        return (
            f"{len(self.gaps)} gaps identified | "
            f"{len(self.included_papers)} papers included | "
            f"{len(self.excluded_papers)} excluded | "
            f"{len(self.clusters)} clusters"
        )


# ---------------------------------------------------------------------------
# LLM client factory — Claude preferred, GPT-4o fallback
# ---------------------------------------------------------------------------

def _get_llm_caller(anthropic_key: Optional[str], openai_key: Optional[str]):
    """
    Returns a synchronous callable: fn(system, user) -> dict | None
    Tries Anthropic Claude first, falls back to OpenAI GPT-4o.
    """
    if anthropic_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=anthropic_key)

            def call_claude(system: str, user: str) -> Optional[dict]:
                for attempt in range(1, 4):
                    try:
                        msg = client.messages.create(
                            model="claude-sonnet-4-20250514",
                            max_tokens=4096,
                            system=system,
                            messages=[{"role": "user", "content": user}],
                        )
                        raw = msg.content[0].text.strip()
                        # Strip markdown fences if present
                        if raw.startswith("```"):
                            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
                        return json.loads(raw)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Claude JSON parse error (attempt {attempt}): {e}")
                    except Exception as e:
                        logger.warning(f"Claude call failed (attempt {attempt}): {e}")
                        if attempt == 3:
                            return None
                        import time; time.sleep(2 ** attempt)
                return None

            return call_claude
        except ImportError:
            logger.warning("anthropic package not installed — falling back to OpenAI.")

    if openai_key:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)

        def call_gpt4o(system: str, user: str) -> Optional[dict]:
            for attempt in range(1, 4):
                try:
                    resp = client.chat.completions.create(
                        model="gpt-4o",
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user",   "content": user},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.2,
                        timeout=90,
                    )
                    return json.loads(resp.choices[0].message.content)
                except Exception as e:
                    logger.warning(f"GPT-4o call failed (attempt {attempt}): {e}")
                    if attempt == 3:
                        return None
                    import time; time.sleep(2 ** attempt)
            return None

        return call_gpt4o

    raise ValueError("Neither Anthropic nor OpenAI API key provided.")


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------

def _prepare_paper_inputs(
    literature: LiteratureResult,
    summarisation: SummarisationResult,
) -> tuple[list[dict], list[dict]]:
    """
    Merges Q1 papers with their Feynman summaries into a unified input list.
    Returns (papers_for_selection, summaries_for_gaps).

    papers_for_selection: [{id, title, abstract}]  — for selection prompt
    summaries_for_gaps:   [{id, title, improvement, limitation, datasets}]  — for gap prompt
    """
    # Build title→summary lookup
    summary_map: dict[str, PaperSummary] = {
        s.paper.title: s for s in summarisation.summaries
    }

    papers_for_selection = []
    summaries_for_gaps   = []

    for i, paper in enumerate(literature.q1_papers[:MAX_PAPERS_IN]):
        pid     = f"P{i+1}"
        summary = summary_map.get(paper.title)

        papers_for_selection.append({
            "id":       pid,
            "title":    paper.title,
            "abstract": paper.abstract or "",
        })

        summaries_for_gaps.append({
            "id":          pid,
            "title":       paper.title,
            "improvement": summary.improvement if summary else "",
            "limitation":  summary.limitation  if summary else "",
            "datasets":    summary.datasets    if summary else "",
        })

    return papers_for_selection, summaries_for_gaps


# ---------------------------------------------------------------------------
# Gap validation — reject unsupported gaps
# ---------------------------------------------------------------------------

def _validate_gaps(gaps: list[dict], valid_paper_ids: set[str]) -> list[dict]:
    """
    Rejects gaps that:
    - Have no evidence citations
    - Cite paper IDs that don't exist in the input set
    - Are duplicates (same title after normalisation)
    Keeps at most MAX_GAPS.
    """
    seen_titles: set[str] = set()
    valid: list[dict] = []

    for gap in gaps:
        # Must have evidence
        evidence = [e for e in gap.get("evidence", []) if e in valid_paper_ids]
        if not evidence:
            logger.debug(f"Gap rejected (no valid evidence): {gap.get('title', '')}")
            continue

        # Deduplicate by normalised title
        norm = gap.get("title", "").lower().strip()
        if norm in seen_titles:
            continue
        seen_titles.add(norm)

        gap["evidence"] = evidence
        valid.append(gap)

        if len(valid) >= MAX_GAPS:
            break

    return valid


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store_gap_analysis(pipeline_id: str, result: GapAnalysisResult) -> None:
    """Stores gap analysis JSON + .md report to Supabase."""
    try:
        from supabase import create_client
        db = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_KEY"],
        )

        # Store structured gaps in gap_analysis table
        db.table("gap_analysis").upsert({
            "pipeline_id": pipeline_id,
            "gaps":        [g.to_dict() for g in result.gaps],
        }, on_conflict="pipeline_id").execute()

        # Store .md report in Supabase Storage
        path = f"{pipeline_id}/gap_report.md"
        db.storage.from_("pipeline-outputs").upload(
            path=path,
            file=result.report_md.encode("utf-8"),
            file_options={"content-type": "text/markdown"},
        )
        logger.info(f"[Module 3] Gap analysis stored for pipeline {pipeline_id}")

    except Exception as e:
        logger.error(f"[Module 3] Storage failed: {e}")


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------

def run_gap_analysis(
    literature: LiteratureResult,
    summarisation: SummarisationResult,
    anthropic_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    pipeline_id: Optional[str] = None,
    store: bool = True,
) -> GapAnalysisResult:
    """
    Main entry point for Module 3.

    Args:
        literature        : Output of Module 1
        summarisation     : Output of Module 2
        anthropic_api_key : Preferred LLM for this module (better at multi-doc reasoning)
        openai_api_key    : Fallback LLM
        pipeline_id       : For storage
        store             : Whether to persist to Supabase

    Returns:
        GapAnalysisResult
    """
    topic  = literature.intent.topic
    result = GapAnalysisResult(topic=topic)

    if not literature.q1_papers:
        logger.warning("[Module 3] No Q1 papers — cannot perform gap analysis.")
        result.error = "no_q1_papers"
        return result

    # ── Get LLM caller ──────────────────────────────────────────────────────
    try:
        llm = _get_llm_caller(anthropic_api_key, openai_api_key)
    except ValueError as e:
        result.error = str(e)
        return result

    # ── Step 1: Prepare inputs ──────────────────────────────────────────────
    papers_for_sel, summaries_for_gaps = _prepare_paper_inputs(literature, summarisation)
    valid_ids = {p["id"] for p in papers_for_sel}
    logger.info(f"[Module 3] Analysing {len(papers_for_sel)} papers on '{topic}'")

    # ── Step 2: Paper selection rationale ──────────────────────────────────
    logger.info("[Module 3] Step 1/3: Paper selection rationale")
    selection_data = llm(
        system="You are a systematic review expert who decides which papers are directly comparable.",
        user=paper_selection_rationale_prompt(topic, papers_for_sel),
    )

    if not selection_data:
        result.error = "selection_rationale_failed"
        return result

    included  = selection_data.get("included", [])
    excluded  = selection_data.get("excluded", [])
    result.included_papers = included
    result.excluded_papers = excluded

    # Build cluster map from included papers
    clusters: dict[str, list[str]] = {}
    for p in included:
        cluster = p.get("cluster", "unclustered")
        clusters.setdefault(cluster, []).append(p["id"])
    result.clusters = clusters

    if not included:
        logger.warning("[Module 3] All papers excluded by selection step.")
        result.error = "all_papers_excluded"
        return result

    logger.info(
        f"[Module 3] {len(included)} included, {len(excluded)} excluded, "
        f"{len(clusters)} clusters: {list(clusters.keys())}"
    )

    # ── Step 3: Gap extraction ───────────────────────────────────────────────
    logger.info("[Module 3] Step 2/3: Gap extraction")
    gap_data = llm(
        system="You are a research gap analyst who identifies specific, evidenced gaps in literature.",
        user=gap_extraction_prompt(topic, clusters, summaries_for_gaps),
    )

    if not gap_data:
        result.error = "gap_extraction_failed"
        return result

    raw_gaps    = gap_data.get("gaps", [])
    valid_gaps  = _validate_gaps(raw_gaps, valid_ids)

    if not valid_gaps:
        logger.warning("[Module 3] No valid gaps found after validation.")
        result.error = "no_valid_gaps"
        return result

    logger.info(f"[Module 3] {len(raw_gaps)} raw gaps → {len(valid_gaps)} after validation")

    # ── Step 4: Gap ranking ──────────────────────────────────────────────────
    logger.info("[Module 3] Step 3/3: Gap ranking")
    ranking_data = llm(
        system="You are a research strategy expert who ranks gaps by potential research impact.",
        user=gap_ranking_prompt(json.dumps(valid_gaps, indent=2), topic),
    )

    if not ranking_data:
        # Ranking failed — use unranked gaps with default ordering
        logger.warning("[Module 3] Ranking failed — using unranked gaps.")
        result.gaps = [
            Gap(rank=i+1, **{k: v for k, v in g.items() if k != "rank"})
            for i, g in enumerate(valid_gaps)
        ]
        result.recommended_focus = "Ranking unavailable — review gaps manually."
    else:
        ranked_list = ranking_data.get("ranked_gaps", [])
        result.recommended_focus = ranking_data.get("recommended_focus", "")

        # Merge ranking data back into gap objects
        rank_map = {r["gap_id"]: r for r in ranked_list}
        gap_objects: list[Gap] = []

        for g in valid_gaps:
            rank_entry = rank_map.get(g["id"], {})
            gap_objects.append(Gap(
                id=g["id"],
                title=g.get("title", ""),
                description=g.get("description", ""),
                evidence=g.get("evidence", []),
                cluster_affected=g.get("cluster_affected", ""),
                gap_type=g.get("gap_type", ""),
                tractability=g.get("tractability", ""),
                tractability_reason=g.get("tractability_reason", ""),
                suggested_experiment=g.get("suggested_experiment", ""),
                rank=rank_entry.get("rank", 99),
                priority_score=rank_entry.get("priority_score", 0.0),
                priority_reason=rank_entry.get("priority_reason", ""),
            ))

        result.gaps = sorted(gap_objects, key=lambda g: g.rank)

    # ── Step 5: Render markdown report ──────────────────────────────────────
    result.report_md = gap_report_md_template(
        topic=topic,
        gaps=[g.to_dict() for g in result.gaps],
        ranked=[{"rank": g.rank, "gap_id": g.id,
                 "priority_score": g.priority_score,
                 "priority_reason": g.priority_reason}
                for g in result.gaps],
        recommended_focus=result.recommended_focus,
        included_papers=included,
        excluded_papers=excluded,
    )

    # ── Step 6: Store ────────────────────────────────────────────────────────
    if store and pipeline_id:
        _store_gap_analysis(pipeline_id, result)

    logger.info(f"[Module 3] Complete. {result.summary_report()}")
    return result
