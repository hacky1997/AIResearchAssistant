"""
module2/agent.py

Feynman Summarisation Agent — Module 2.

Takes the LiteratureResult from Module 1 and produces:
  - One structured JSON summary per paper (stored in Supabase)
  - One .md file per paper (stored in Supabase Storage)
  - One combined summaries.md file covering all papers

Design decisions:
  - Papers are summarised concurrently (asyncio) — a 20-paper batch
    with sequential GPT-4o-mini calls takes ~4 min; concurrent takes ~25s
  - Max concurrency = 5 to stay well inside OpenAI rate limits
  - Each summary goes through a faithfulness check — catches hallucinated
    numbers or dataset names that aren't in the abstract
  - If faithfulness check fails, the summary is flagged but not discarded —
    the issue is stored so the human can review it at HITL stage
  - arXiv papers are summarised too — they're flagged as unvalidated
    but often contain the most recent work
  - LLM used: gpt-4o-mini for summaries (fast, cheap, good enough)
    gpt-4o for faithfulness check (needs stronger reasoning)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from openai import AsyncOpenAI

from module1.agent import LiteratureResult
from module1.fetcher import Paper
from module2.prompts import (
    faithfulness_check_prompt,
    markdown_render_prompt,
    summary_system_prompt,
    summary_user_prompt,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_CONCURRENT   = 5      # max parallel LLM calls
SUMMARY_MODEL    = "gpt-4o-mini"
CHECK_MODEL      = "gpt-4o-mini"   # same model — faithfulness check is cheap
MAX_RETRIES      = 3
ABSTRACT_MINIMUM = 80     # chars — skip summarisation if abstract too short


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------

@dataclass
class PaperSummary:
    paper:              Paper
    one_liner:          str
    mechanism:          str
    improvement:        str
    datasets:           str
    limitation:         str
    keywords:           list[str]
    why_matters:        str
    markdown:           str           # rendered .md content
    faithfulness_ok:    bool = True
    faithfulness_issues: list[str] = field(default_factory=list)
    error:              Optional[str] = None   # set if summarisation failed

    def to_db_row(self, pipeline_id: str, paper_db_id: Optional[int]) -> dict:
        return {
            "pipeline_id": pipeline_id,
            "paper_id":    paper_db_id,
            "summary_md":  self.markdown,
            "word_count":  len(self.markdown.split()),
        }


@dataclass
class SummarisationResult:
    summaries:       list[PaperSummary] = field(default_factory=list)
    failed:          list[Paper]        = field(default_factory=list)
    combined_md:     str                = ""
    total_processed: int                = 0
    total_failed:    int                = 0

    def summary_report(self) -> str:
        flagged = [s for s in self.summaries if not s.faithfulness_ok]
        return (
            f"Summarised {self.total_processed} papers | "
            f"{self.total_failed} failed | "
            f"{len(flagged)} flagged by faithfulness check"
        )


# ---------------------------------------------------------------------------
# Core LLM calls (async)
# ---------------------------------------------------------------------------

async def _call_llm(
    client: AsyncOpenAI,
    system: str,
    user: str,
    model: str,
    retries: int = MAX_RETRIES,
) -> Optional[dict]:
    """
    Single LLM call expecting JSON output.
    Returns parsed dict or None on failure after retries.
    """
    for attempt in range(1, retries + 1):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=0.3,
                response_format={"type": "json_object"},
                timeout=60,
            )
            raw = resp.choices[0].message.content
            return json.loads(raw)

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error (attempt {attempt}): {e}")
            if attempt == retries:
                return None

        except Exception as e:
            logger.warning(f"LLM call failed (attempt {attempt}): {e}")
            if attempt == retries:
                return None
            await asyncio.sleep(2 ** attempt)   # exponential backoff

    return None


# ---------------------------------------------------------------------------
# Per-paper summarisation
# ---------------------------------------------------------------------------

async def _summarise_paper(
    client: AsyncOpenAI,
    paper: Paper,
    semaphore: asyncio.Semaphore,
) -> PaperSummary:
    """
    Summarises a single paper. Runs faithfulness check on the result.
    Semaphore limits concurrent LLM calls.
    """
    async with semaphore:
        logger.debug(f"Summarising: {paper.title[:60]}")

        # Guard: skip if abstract is too short to summarise meaningfully
        abstract = (paper.abstract or "").strip()
        if len(abstract) < ABSTRACT_MINIMUM:
            logger.info(f"Skipping (abstract too short): {paper.title[:50]}")
            return PaperSummary(
                paper=paper,
                one_liner="Abstract not available — manual review required.",
                mechanism="",
                improvement="",
                datasets="",
                limitation="",
                keywords=paper.keywords if hasattr(paper, "keywords") else [],
                why_matters="",
                markdown=f"# {paper.title}\n\n_Abstract not available for summarisation._\n",
                faithfulness_ok=True,
                error="abstract_too_short",
            )

        # Step 1: Generate summary
        summary_data = await _call_llm(
            client=client,
            system=summary_system_prompt(),
            user=summary_user_prompt(
                title=paper.title,
                abstract=abstract,
                authors=paper.authors,
                year=paper.year or 0,
                venue=paper.venue or "Unknown venue",
            ),
            model=SUMMARY_MODEL,
        )

        if not summary_data:
            return PaperSummary(
                paper=paper,
                one_liner="",
                mechanism="",
                improvement="",
                datasets="",
                limitation="",
                keywords=[],
                why_matters="",
                markdown=f"# {paper.title}\n\n_Summarisation failed — manual review required._\n",
                error="llm_call_failed",
            )

        # Step 2: Faithfulness check
        check_data = await _call_llm(
            client=client,
            system="You are a factual accuracy checker for research summaries.",
            user=faithfulness_check_prompt(
                summary_json=json.dumps(summary_data, indent=2),
                abstract=abstract,
            ),
            model=CHECK_MODEL,
        )

        faithfulness_ok     = True
        faithfulness_issues = []
        if check_data:
            faithfulness_ok     = check_data.get("passed", True)
            faithfulness_issues = check_data.get("issues", [])
            if not faithfulness_ok:
                logger.warning(
                    f"Faithfulness issues in '{paper.title[:50]}': "
                    f"{faithfulness_issues}"
                )

        # Step 3: Render markdown
        paper_meta = {
            "title":         paper.title,
            "authors":       paper.authors,
            "year":          paper.year,
            "venue":         paper.venue,
            "doi":           paper.doi,
            "is_q1":         paper.is_q1,
            "citation_count": paper.citation_count,
            "source":        paper.source,
        }
        md = markdown_render_prompt(summary_data, paper_meta)

        return PaperSummary(
            paper=paper,
            one_liner=summary_data.get("one_liner", ""),
            mechanism=summary_data.get("mechanism", ""),
            improvement=summary_data.get("improvement", ""),
            datasets=summary_data.get("datasets", ""),
            limitation=summary_data.get("limitation", ""),
            keywords=summary_data.get("keywords", []),
            why_matters=summary_data.get("why_this_paper_matters", ""),
            markdown=md,
            faithfulness_ok=faithfulness_ok,
            faithfulness_issues=faithfulness_issues,
        )


# ---------------------------------------------------------------------------
# Combined markdown builder
# ---------------------------------------------------------------------------

def _build_combined_md(summaries: list[PaperSummary], topic: str) -> str:
    """
    Produces a single summaries.md file with all papers.
    Sorted: Q1 papers first by citation count, then arXiv preprints.
    """
    q1_papers  = [s for s in summaries if s.paper.is_q1 is True]
    pre_papers = [s for s in summaries if s.paper.is_q1 is not True]

    q1_papers.sort(key=lambda s: s.paper.citation_count, reverse=True)

    lines = [
        f"# Literature Summaries — {topic}\n",
        f"_Generated by Feynman Summarisation Agent · {len(summaries)} papers_\n",
        "---\n",
    ]

    if q1_papers:
        lines.append(f"## Q1 Validated Papers ({len(q1_papers)})\n")
        for i, s in enumerate(q1_papers, 1):
            flag = "" if s.faithfulness_ok else " ⚠️ _faithfulness check flagged_"
            lines.append(f"### {i}. {s.paper.title}{flag}\n")
            lines.append(s.markdown)
            lines.append("\n---\n")

    if pre_papers:
        lines.append(f"## arXiv Preprints / Unvalidated ({len(pre_papers)})\n")
        lines.append(
            "_These papers have not been Q1 validated. "
            "Include with caution in related work._\n"
        )
        for i, s in enumerate(pre_papers, 1):
            lines.append(f"### {i}. {s.paper.title}\n")
            lines.append(s.markdown)
            lines.append("\n---\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store_summaries(
    pipeline_id: str,
    summaries: list[PaperSummary],
    combined_md: str,
) -> None:
    """
    Stores summaries in Supabase `paper_summaries` table.
    Combined .md stored in Supabase Storage.
    Storage failures are logged but non-fatal.
    """
    try:
        from supabase import create_client
        db = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_KEY"],
        )

        # Fetch paper DB IDs so we can link summaries → papers
        result = db.table("papers") \
            .select("id,doi,title") \
            .eq("pipeline_id", pipeline_id) \
            .execute()

        # Build doi→id and title→id lookup
        doi_to_id   = {r["doi"]: r["id"] for r in result.data if r.get("doi")}
        title_to_id = {r["title"]: r["id"] for r in result.data}

        rows = []
        for s in summaries:
            if s.error:
                continue
            paper_id = doi_to_id.get(s.paper.doi) or title_to_id.get(s.paper.title)
            rows.append(s.to_db_row(pipeline_id, paper_id))

        if rows:
            db.table("paper_summaries").insert(rows).execute()
            logger.info(f"Stored {len(rows)} summaries for pipeline {pipeline_id}")

        # Store combined .md in Supabase Storage
        path = f"{pipeline_id}/summaries.md"
        db.storage.from_("pipeline-outputs").upload(
            path=path,
            file=combined_md.encode("utf-8"),
            file_options={"content-type": "text/markdown"},
        )
        logger.info(f"Uploaded summaries.md to storage: {path}")

    except Exception as e:
        logger.error(f"Summary storage failed: {e}")


# ---------------------------------------------------------------------------
# Main agent entry point
# ---------------------------------------------------------------------------

async def run_summarisation_async(
    literature: LiteratureResult,
    openai_api_key: str,
    pipeline_id: Optional[str] = None,
    store: bool = True,
    include_arxiv: bool = True,
) -> SummarisationResult:
    """
    Async entry point — called directly in async contexts (background tasks).

    Args:
        literature     : Output of Module 1
        openai_api_key : Decrypted key from session
        pipeline_id    : For storage linkage
        store          : Whether to persist to Supabase
        include_arxiv  : Whether to summarise arXiv preprints too

    Returns:
        SummarisationResult
    """
    client    = AsyncOpenAI(api_key=openai_api_key)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    result    = SummarisationResult()

    # Determine which papers to summarise
    papers_to_summarise = list(literature.q1_papers)
    if include_arxiv:
        papers_to_summarise += literature.arxiv_papers

    if not papers_to_summarise:
        logger.warning("[Module 2] No papers to summarise.")
        return result

    logger.info(f"[Module 2] Summarising {len(papers_to_summarise)} papers "
                f"(concurrency={MAX_CONCURRENT})")

    # Run all summaries concurrently under the semaphore
    tasks = [
        _summarise_paper(client, paper, semaphore)
        for paper in papers_to_summarise
    ]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    # Separate successes from failures
    for paper, res in zip(papers_to_summarise, raw_results):
        if isinstance(res, Exception):
            logger.error(f"Unhandled exception for '{paper.title[:50]}': {res}")
            result.failed.append(paper)
        elif res.error:
            logger.warning(f"Summarisation error for '{paper.title[:50]}': {res.error}")
            result.failed.append(paper)
        else:
            result.summaries.append(res)

    result.total_processed = len(result.summaries)
    result.total_failed    = len(result.failed)

    # Build combined markdown
    result.combined_md = _build_combined_md(
        result.summaries,
        topic=literature.intent.topic,
    )

    # Store
    if store and pipeline_id:
        _store_summaries(pipeline_id, result.summaries, result.combined_md)

    logger.info(f"[Module 2] {result.summary_report()}")
    return result


def run_summarisation(
    literature: LiteratureResult,
    openai_api_key: str,
    pipeline_id: Optional[str] = None,
    store: bool = True,
    include_arxiv: bool = True,
) -> SummarisationResult:
    """
    Sync wrapper — for use in non-async contexts (tests, CLI).
    """
    return asyncio.run(run_summarisation_async(
        literature=literature,
        openai_api_key=openai_api_key,
        pipeline_id=pipeline_id,
        store=store,
        include_arxiv=include_arxiv,
    ))
