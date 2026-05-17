"""
module7/writer.py

Final Paper Writer — Module 7b.

Takes:
  - LatexDraftResult (Module 5 v1 draft)
  - FetchedResults (Module 7a)
  - ResearchIntent (Module 0)

Produces:
  - Final .tex with results sections filled in
  - Updated .bib
  - Versioned filename: YYYY_slug_v2.tex

What gets filled in:
  1. \\experiments section — generated from results context
  2. \\results section    — generated from actual metrics
  3. \\discussion section — generated from comparison analysis
  4. Results table        — deterministic from FetchedResults (no LLM)
  5. TODO comments replaced with real content

Design decisions:
  - The results table is ALWAYS deterministic (LaTeX from pandas).
    LLMs must never generate numbers — they'll hallucinate them.
  - The narrative sections (experiments, results, discussion) use GPT-4o.
    These are prose, not numbers, so LLM generation is appropriate.
  - Each narrative section receives ONLY the metrics it needs —
    no full context dump. This prevents the LLM from speculating about
    sections it hasn't seen.
  - The improvement delta (proposed vs baseline) is computed in Python
    and passed as a concrete number to the prompt.
    The LLM is never asked to compute the delta itself.
  - v2 draft is stored separately — v1 is preserved for rollback.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from openai import OpenAI

from core.models import ResearchIntent
from module5.agent import LatexDraftResult
from module7.fetcher import ExperimentResult, FetchedResults

logger = logging.getLogger(__name__)

CURRENT_YEAR = datetime.now(timezone.utc).year


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------

@dataclass
class FinalPaperResult:
    pipeline_id:   Optional[str]
    topic:         str
    tex_content:   str
    bib_content:   str
    filename:      str
    version:       int   = 2
    storage_path:  Optional[str] = None
    sections_filled: list[str]   = field(default_factory=list)
    error:         Optional[str] = None

    def summary(self) -> str:
        return (
            f"Final paper v{self.version}: {self.filename} | "
            f"Sections filled: {', '.join(self.sections_filled)}"
        )


# ---------------------------------------------------------------------------
# Results table generator (deterministic — no LLM)
# ---------------------------------------------------------------------------

def _build_results_table_latex(
    results: list[ExperimentResult],
    dataset_name: str,
    topic: str,
) -> str:
    """
    Generates a LaTeX table from results. No LLM.
    Columns: Model | Accuracy | F1 | Precision | Recall
    Best row is bolded.
    """
    best = max(results, key=lambda r: r.best_metric) if results else None

    # Determine which metric columns are populated
    has_accuracy  = any(r.accuracy  is not None for r in results)
    has_f1        = any(r.f1        is not None for r in results)
    has_precision = any(r.precision is not None for r in results)
    has_recall    = any(r.recall    is not None for r in results)

    col_spec = "l" + "".join([
        "c" if has_accuracy  else "",
        "c" if has_f1        else "",
        "c" if has_precision else "",
        "c" if has_recall    else "",
    ])

    header_parts = ["\\textbf{Model}"]
    if has_accuracy:  header_parts.append("\\textbf{Accuracy}")
    if has_f1:        header_parts.append("\\textbf{F1}")
    if has_precision: header_parts.append("\\textbf{Precision}")
    if has_recall:    header_parts.append("\\textbf{Recall}")
    header_row = " & ".join(header_parts) + " \\\\"

    rows = []
    for r in sorted(results, key=lambda x: x.best_metric, reverse=True):
        is_best   = r is best
        def _fmt(v):
            if v is None: return "--"
            s = f"{v:.4f}"
            return f"\\textbf{{{s}}}" if is_best else s

        parts = [r.model if not is_best else f"\\textbf{{{r.model}}}"]
        if has_accuracy:  parts.append(_fmt(r.accuracy))
        if has_f1:        parts.append(_fmt(r.f1))
        if has_precision: parts.append(_fmt(r.precision))
        if has_recall:    parts.append(_fmt(r.recall))
        rows.append(" & ".join(parts) + " \\\\")

    rows_str = "\n    ".join(rows)

    return (
        f"\\begin{{table}}[h]\n"
        f"  \\centering\n"
        f"  \\caption{{Results on the {dataset_name} dataset.}}\n"
        f"  \\label{{tab:results}}\n"
        f"  \\begin{{tabular}}{{{col_spec}}}\n"
        f"    \\toprule\n"
        f"    {header_row}\n"
        f"    \\midrule\n"
        f"    {rows_str}\n"
        f"    \\bottomrule\n"
        f"  \\end{{tabular}}\n"
        f"\\end{{table}}"
    )


# ---------------------------------------------------------------------------
# Improvement delta calculator
# ---------------------------------------------------------------------------

def _compute_delta(
    baseline: Optional[ExperimentResult],
    proposed: Optional[ExperimentResult],
) -> dict[str, str]:
    """
    Computes improvement deltas between proposed and baseline.
    Returns formatted strings for use in prompts.
    """
    if not baseline or not proposed:
        return {"f1_delta": "N/A", "acc_delta": "N/A", "summary": "comparison unavailable"}

    deltas: dict[str, str] = {}

    if proposed.f1 is not None and baseline.f1 is not None:
        delta = proposed.f1 - baseline.f1
        sign  = "+" if delta >= 0 else ""
        deltas["f1_delta"] = f"{sign}{delta:.4f} ({sign}{delta*100:.2f}pp)"
    else:
        deltas["f1_delta"] = "N/A"

    if proposed.accuracy is not None and baseline.accuracy is not None:
        delta = proposed.accuracy - baseline.accuracy
        sign  = "+" if delta >= 0 else ""
        deltas["acc_delta"] = f"{sign}{delta:.4f} ({sign}{delta*100:.2f}pp)"
    else:
        deltas["acc_delta"] = "N/A"

    # Human-readable summary for prompt
    primary_metric = "F1" if proposed.f1 is not None else "Accuracy"
    primary_delta  = deltas.get("f1_delta" if proposed.f1 is not None else "acc_delta", "N/A")
    deltas["summary"] = (
        f"{proposed.model} vs {baseline.model}: "
        f"{primary_metric} delta = {primary_delta}"
    )

    return deltas


# ---------------------------------------------------------------------------
# LLM section generators
# ---------------------------------------------------------------------------

def _call_llm(client: OpenAI, system: str, user: str) -> str:
    """Single LLM call with retry. Returns raw text."""
    for attempt in range(1, 4):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=0.3,
                timeout=90,
            )
            raw = resp.choices[0].message.content or ""
            # Strip markdown fences if present
            raw = re.sub(r"^```(?:latex|tex)?\n?", "", raw.strip(), flags=re.MULTILINE)
            raw = re.sub(r"\n?```$", "", raw.strip(), flags=re.MULTILINE)
            return raw.strip()
        except Exception as e:
            logger.warning(f"LLM call failed (attempt {attempt}): {e}")
            if attempt == 3:
                return f"% TODO: LLM generation failed — {e}"
            import time; time.sleep(2 ** attempt)
    return "% TODO: LLM generation failed"


def _gen_experiments_section(
    client: OpenAI,
    topic: str,
    dataset_name: str,
    method_name: str,
    results: list[ExperimentResult],
) -> str:
    models_str = "\n".join(f"  - {r.model}" for r in results)
    return _call_llm(
        client,
        "You are writing the Experiments section of a research paper. Output raw LaTeX only.",
        f"""Write the Experiments section for a research paper.

Topic: {topic}
Method: {method_name}
Dataset: {dataset_name}
Models compared:
{models_str}

Rules:
- 300–450 words
- Subsections: \\subsection{{Experimental Setup}}, \\subsection{{Baselines}}
- Experimental Setup: describe the dataset, train/val/test splits (use placeholder values like "80/10/10 split"), hardware (use "standard GPU environment"), and training procedure
- Baselines: one sentence per model describing what it represents
- Do NOT include result numbers — those go in the Results section
- Write in past tense ("We trained...", "We evaluated...")
- Output: \\section{{Experiments}} followed by content

Output ONLY the LaTeX for this section."""
    )


def _gen_results_section(
    client: OpenAI,
    topic: str,
    dataset_name: str,
    method_name: str,
    fetched: FetchedResults,
    delta: dict[str, str],
    table_latex: str,
) -> str:
    best  = fetched.best_model
    prop  = fetched.proposed_model
    base  = fetched.baseline_model

    metrics_str = ""
    if prop:
        metrics_str += f"\nProposed ({prop.model}): accuracy={prop.accuracy}, f1={prop.f1}"
    if base:
        metrics_str += f"\nBaseline ({base.model}): accuracy={base.accuracy}, f1={base.f1}"

    return _call_llm(
        client,
        "You are writing the Results section of a research paper. Output raw LaTeX only.",
        f"""Write the Results section for a research paper.

Topic: {topic}
Dataset: {dataset_name}
Method: {method_name}

Actual experiment metrics:{metrics_str}
Improvement summary: {delta['summary']}

LaTeX results table (INSERT THIS VERBATIM in the section):
{table_latex}

Rules:
- 300–450 words
- Structure: brief intro sentence → insert the table → narrative analysis paragraph → error analysis paragraph
- INSERT THE TABLE using: \\input{{results_table}} or paste it directly
- State the improvement over baseline using the EXACT numbers above — do not round differently
- Discuss which metric improved most and why
- Note at least one case where the method did NOT improve
- Write in past tense
- Output: \\section{{Results}} followed by content

Output ONLY the LaTeX for this section."""
    )


def _gen_discussion_section(
    client: OpenAI,
    topic: str,
    method_name: str,
    delta: dict[str, str],
    top_gaps: list,
) -> str:
    gaps_str = "\n".join(f"  - {g.title}" for g in top_gaps[:3])
    return _call_llm(
        client,
        "You are writing the Discussion section of a research paper. Output raw LaTeX only.",
        f"""Write the Discussion section for a research paper.

Topic: {topic}
Method: {method_name}
Improvement: {delta['summary']}

Gaps this work addressed:
{gaps_str}

Rules:
- 300–400 words
- Structure: what the results mean → limitations of the approach → broader implications
- Be honest about limitations — do not oversell
- Connect improvements back to the specific gaps identified in the literature review
- Suggest one concrete next experiment
- Write in present/past tense mix ("The results suggest...", "We observed...")
- Output: \\section{{Discussion}} followed by content

Output ONLY the LaTeX for this section."""
    )


# ---------------------------------------------------------------------------
# Draft updater — replaces TODO placeholders in v1 draft
# ---------------------------------------------------------------------------

def _inject_section(
    tex: str,
    section_name: str,
    new_content: str,
) -> str:
    r"""
    Replaces TODO placeholder for a section with generated content.
    Handles both % TODO: {section_name} and existing placeholder patterns.
    """
    # Pattern 1: exact TODO comment from Module 5 assembly
    pattern1 = f"% TODO: fill after running experiments"
    if pattern1 in tex and section_name in ("experiments", "results"):
        # Replace the first occurrence for experiments, second for results
        tex = tex.replace(pattern1, new_content, 1)
        return tex

    # Pattern 2: section already exists but is empty/placeholder
    section_pattern = re.compile(
        rf"(\\section\{{{section_name.replace('_', ' ').title()}\}})[^\n]*\n(% TODO[^\n]*\n)?",
        re.IGNORECASE,
    )
    if section_pattern.search(tex):
        tex = section_pattern.sub(new_content + "\n", tex)
        return tex

    # Pattern 3: append before \end{document}
    if "\\end{document}" in tex:
        tex = tex.replace("\\end{document}", new_content + "\n\n\\end{document}")

    return tex


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store_final_paper(pipeline_id: str, result: FinalPaperResult) -> str:
    """Stores final .tex and .bib to Supabase Storage."""
    try:
        from supabase import create_client
        db = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_KEY"],
        )

        tex_path = f"{pipeline_id}/{result.filename}"
        bib_path = f"{pipeline_id}/references.bib"

        db.storage.from_("pipeline-outputs").upload(
            path=tex_path,
            file=result.tex_content.encode("utf-8"),
            file_options={"content-type": "application/x-latex"},
        )
        db.storage.from_("pipeline-outputs").upload(
            path=bib_path,
            file=result.bib_content.encode("utf-8"),
            file_options={"content-type": "application/x-bibtex"},
        )

        # Mark v2 as final in DB
        db.table("latex_drafts").insert({
            "pipeline_id":  pipeline_id,
            "version":      result.version,
            "filename":     result.filename,
            "storage_path": tex_path,
            "is_final":     True,
        }).execute()

        logger.info(f"[Module 7] Final paper stored: {tex_path}")
        return tex_path

    except Exception as e:
        logger.error(f"[Module 7] Storage failed: {e}")
        return ""


# ---------------------------------------------------------------------------
# Main writer
# ---------------------------------------------------------------------------

def run_final_paper_writer(
    intent: ResearchIntent,
    draft: LatexDraftResult,
    fetched: FetchedResults,
    gap_result=None,
    openai_api_key: str = "",
    dataset_name: str   = "the dataset",
    pipeline_id: Optional[str] = None,
    store: bool = True,
) -> FinalPaperResult:
    """
    Main entry point for Module 7b.

    Args:
        intent         : ResearchIntent (Module 0)
        draft          : v1 LatexDraftResult (Module 5)
        fetched        : FetchedResults (Module 7a)
        gap_result     : GapAnalysisResult (Module 3) for discussion gaps
        openai_api_key : For GPT-4o
        dataset_name   : Name of the dataset used in experiments
        pipeline_id    : For storage
        store          : Whether to persist to Supabase

    Returns:
        FinalPaperResult (v2 paper)
    """
    client = OpenAI(api_key=openai_api_key)
    topic       = intent.topic
    method_name = draft.method_name or "ProposedMethod"
    gaps        = gap_result.top_gaps(3) if gap_result else []

    result = FinalPaperResult(
        pipeline_id=pipeline_id,
        topic=topic,
        tex_content=draft.tex_content,   # start from v1
        bib_content=draft.bib_content,
        filename="",
        version=2,
    )

    logger.info(
        f"[Module 7] Writing final paper | method={method_name} | "
        f"{len(fetched.results)} result rows"
    )

    # ── Step 1: Build results table (deterministic) ──────────────────────────
    table_latex = _build_results_table_latex(
        fetched.results, dataset_name, topic
    )
    delta = _compute_delta(fetched.baseline_model, fetched.proposed_model)
    logger.info(f"[Module 7] Improvement: {delta['summary']}")

    # ── Step 2: Generate experiments section ────────────────────────────────
    logger.info("[Module 7] Step 1/3: Experiments section")
    exp_content = _gen_experiments_section(
        client, topic, dataset_name, method_name, fetched.results
    )
    result.tex_content = _inject_section(result.tex_content, "experiments", exp_content)
    result.sections_filled.append("experiments")

    # ── Step 3: Generate results section ────────────────────────────────────
    logger.info("[Module 7] Step 2/3: Results section")
    res_content = _gen_results_section(
        client, topic, dataset_name, method_name, fetched, delta, table_latex
    )
    result.tex_content = _inject_section(result.tex_content, "results", res_content)
    result.sections_filled.append("results")

    # ── Step 4: Generate discussion section ─────────────────────────────────
    logger.info("[Module 7] Step 3/3: Discussion section")
    disc_content = _gen_discussion_section(
        client, topic, method_name, delta, gaps
    )
    result.tex_content = _inject_section(result.tex_content, "discussion", disc_content)
    result.sections_filled.append("discussion")

    # ── Step 5: Filename ─────────────────────────────────────────────────────
    slug = re.sub(r"[^a-z0-9]", "_", topic.lower())[:30].strip("_")
    result.filename = f"{CURRENT_YEAR}_{slug}_v{result.version}.tex"

    # ── Step 6: Store ────────────────────────────────────────────────────────
    if store and pipeline_id:
        path = _store_final_paper(pipeline_id, result)
        result.storage_path = path

    logger.info(f"[Module 7] {result.summary()}")
    return result
