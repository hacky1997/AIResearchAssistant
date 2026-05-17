"""
module5/agent.py

LaTeX Draft Agent — Module 5.

Input:
  - ResearchIntent (Module 0)
  - LiteratureResult (Module 1)
  - SummarisationResult (Module 2)
  - GapAnalysisResult (Module 3)
  - DatasetFetchResult (Module 4)
  - ParsedTemplate (from template_parser)

Output:
  - LatexDraftResult containing:
    - Full .tex file content (v1 draft)
    - references.bib content
    - Per-section content dict
    - Storage path in Supabase

Pipeline:
  1. Generate method hint (cheap LLM call, used in abstract + conclusion)
  2. Generate each required section sequentially
     - Abstract first (needed for context in intro)
     - Introduction second (references abstract framing)
     - Related work (uses clusters from Module 3)
     - Methodology (uses gaps + datasets)
     - Conclusion (uses abstract framing)
  3. Generate BibTeX references (deterministic — no LLM)
  4. Assemble full .tex using LATEX_DOCUMENT_WRAPPER
  5. Store versioned .tex + .bib to Supabase Storage

Design decisions:
  - Sections generated SEQUENTIALLY not concurrently.
    Each section's framing depends on the previous one. Abstract sets
    the tone; introduction references it; conclusion mirrors it.
    Concurrent generation produces incoherent papers.
  - GPT-4o used for all sections (not mini). LaTeX generation requires
    precise formatting. gpt-4o-mini produces more formatting errors
    (unclosed environments, wrong escape sequences) at a rate that
    makes post-processing painful.
  - Each section is validated for basic LaTeX hygiene before assembly.
    If a section fails validation, it's marked with a TODO comment
    rather than blocking the whole draft.
  - The .bib file is generated deterministically from paper metadata.
    LLMs must NEVER generate BibTeX — they hallucinate DOIs and authors.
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
from module1.agent import LiteratureResult
from module1.fetcher import Paper
from module2.agent import SummarisationResult
from module3.agent import GapAnalysisResult
from module4.dataset_agent import DatasetFetchResult
from module5.template_parser import ParsedTemplate, load_template, LATEX_DOCUMENT_WRAPPER
from module5.prompts import (
    _cite_key,
    abstract_prompt,
    conclusion_prompt,
    introduction_prompt,
    methodology_prompt,
    proposed_method_hint_prompt,
    references_prompt,
    related_work_prompt,
)

logger = logging.getLogger(__name__)

CURRENT_YEAR = datetime.now(timezone.utc).year


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------

@dataclass
class SectionDraft:
    name:      str
    content:   str            # raw LaTeX content
    required:  bool
    warnings:  list[str]      = field(default_factory=list)
    skipped:   bool           = False
    skip_reason: Optional[str] = None


@dataclass
class LatexDraftResult:
    pipeline_id:     Optional[str]
    topic:           str
    tex_content:     str                        # full .tex file
    bib_content:     str                        # references.bib
    sections:        dict[str, SectionDraft]    # section_name → draft
    method_name:     str
    method_hint:     str
    version:         int   = 1
    filename:        str   = ""
    storage_path:    Optional[str] = None
    error:           Optional[str] = None

    def has_warnings(self) -> bool:
        return any(s.warnings for s in self.sections.values())

    def warning_summary(self) -> list[str]:
        msgs = []
        for name, sec in self.sections.items():
            for w in sec.warnings:
                msgs.append(f"[{name}] {w}")
        return msgs

    def summary(self) -> str:
        ok  = sum(1 for s in self.sections.values() if not s.skipped)
        skipped = sum(1 for s in self.sections.values() if s.skipped)
        return (
            f"Draft v{self.version} | Method: {self.method_name} | "
            f"{ok} sections generated | {skipped} skipped"
        )


# ---------------------------------------------------------------------------
# LaTeX hygiene validator
# ---------------------------------------------------------------------------

_LATEX_WARNINGS = [
    (r"\\begin\{(\w+)\}", r"\\end\{\1\}",
     "Possible unclosed environment: \\begin{{{env}}} without \\end{{{env}}}"),
]


def _validate_latex_section(content: str, section_name: str) -> list[str]:
    """
    Checks for common LaTeX errors in a section.
    Returns list of warning strings (empty = clean).
    """
    warnings: list[str] = []

    # Check for markdown leakage
    if re.search(r"^#{1,3}\s", content, re.MULTILINE):
        warnings.append("Markdown heading detected — LLM may have output markdown instead of LaTeX.")

    if "```" in content:
        warnings.append("Markdown code fence detected in LaTeX output.")

    # Check balanced environments
    begins = re.findall(r"\\begin\{(\w+)\}", content)
    ends   = re.findall(r"\\end\{(\w+)\}", content)
    for env in set(begins):
        b_count = begins.count(env)
        e_count = ends.count(env)
        if b_count != e_count:
            warnings.append(
                f"Unbalanced environment '{env}': "
                f"{b_count} \\begin vs {e_count} \\end."
            )

    # Check for invented citation keys (heuristic: keys not matching author+year+word pattern)
    cite_keys = re.findall(r"\\cite\{([^}]+)\}", content)
    for key in cite_keys:
        if not re.match(r"^[a-z]+\d{4}[a-z]+$", key.strip()):
            warnings.append(f"Citation key '{key}' does not match expected format (authorYEARword).")

    return warnings


def _strip_markdown_fences(text: str) -> str:
    """Remove markdown code fences that LLMs sometimes wrap LaTeX in."""
    text = re.sub(r"^```(?:latex|tex)?\n?", "", text.strip(), flags=re.MULTILINE)
    text = re.sub(r"\n?```$", "", text.strip(), flags=re.MULTILINE)
    return text.strip()


# ---------------------------------------------------------------------------
# LLM caller
# ---------------------------------------------------------------------------

def _call_llm(client: OpenAI, prompt: str, system: str, json_mode: bool = False) -> str:
    """Single LLM call with retry. Returns raw text."""
    kwargs: dict = dict(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.4,
        timeout=120,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(1, 4):
        try:
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except Exception as e:
            logger.warning(f"LLM call failed (attempt {attempt}): {e}")
            if attempt == 3:
                raise
            import time; time.sleep(2 ** attempt)
    return ""


# ---------------------------------------------------------------------------
# Method hint generation
# ---------------------------------------------------------------------------

def _generate_method_hint(
    client: OpenAI,
    intent: ResearchIntent,
    gaps: list,
) -> tuple[str, str]:
    """
    Returns (method_name, one_sentence_description).
    Falls back to generic names if LLM call fails.
    """
    try:
        raw = _call_llm(
            client,
            proposed_method_hint_prompt(
                topic=intent.topic,
                top_gaps=gaps[:3],
                domain=intent.domain or intent.topic,
            ),
            system="You are a research naming expert. Output only valid JSON.",
            json_mode=True,
        )
        data = json.loads(raw)
        return data.get("method_name", "ProposedMethod"), data.get("one_sentence", intent.topic)
    except Exception as e:
        logger.warning(f"Method hint generation failed: {e}")
        slug = re.sub(r"[^a-zA-Z]", "", intent.topic.title().replace(" ", ""))[:20]
        return f"{slug}Model", f"A novel approach to {intent.topic}."


# ---------------------------------------------------------------------------
# Section generators
# ---------------------------------------------------------------------------

def _gen_abstract(
    client: OpenAI,
    intent: ResearchIntent,
    gaps: list,
    method_hint: str,
) -> SectionDraft:
    try:
        content = _call_llm(
            client,
            abstract_prompt(
                topic=intent.topic,
                problem_statement=intent.problem_statement or intent.topic,
                top_gaps=gaps[:2],
                proposed_method_hint=method_hint,
            ),
            system="You are a research paper writer. Output raw LaTeX only — no markdown, no fences.",
        )
        content  = _strip_markdown_fences(content)
        warnings = _validate_latex_section(content, "abstract")
        return SectionDraft(name="abstract", content=content, required=True, warnings=warnings)
    except Exception as e:
        return SectionDraft(
            name="abstract", content="% TODO: Abstract generation failed.",
            required=True, warnings=[str(e)], skipped=True, skip_reason=str(e),
        )


def _gen_introduction(
    client: OpenAI,
    intent: ResearchIntent,
    papers: list[Paper],
    summaries: list,
    gaps: list,
) -> SectionDraft:
    try:
        content  = _call_llm(
            client,
            introduction_prompt(intent.topic, intent.problem_statement or "", papers, summaries, gaps),
            system="You are a research paper writer. Output raw LaTeX only.",
        )
        content  = _strip_markdown_fences(content)
        warnings = _validate_latex_section(content, "introduction")
        return SectionDraft(name="introduction", content=content, required=True, warnings=warnings)
    except Exception as e:
        return SectionDraft(
            name="introduction", content="% TODO: Introduction generation failed.",
            required=True, warnings=[str(e)], skipped=True, skip_reason=str(e),
        )


def _gen_related_work(
    client: OpenAI,
    intent: ResearchIntent,
    papers: list[Paper],
    summaries: list,
    clusters: dict,
) -> SectionDraft:
    try:
        content  = _call_llm(
            client,
            related_work_prompt(intent.topic, papers, summaries, clusters),
            system="You are a research paper writer. Output raw LaTeX only.",
        )
        content  = _strip_markdown_fences(content)
        warnings = _validate_latex_section(content, "related_work")
        return SectionDraft(name="related_work", content=content, required=True, warnings=warnings)
    except Exception as e:
        return SectionDraft(
            name="related_work", content="% TODO: Related work generation failed.",
            required=True, warnings=[str(e)], skipped=True, skip_reason=str(e),
        )


def _gen_methodology(
    client: OpenAI,
    intent: ResearchIntent,
    gaps: list,
    datasets: list[dict],
) -> SectionDraft:
    try:
        content  = _call_llm(
            client,
            methodology_prompt(
                topic=intent.topic,
                problem_statement=intent.problem_statement or "",
                top_gaps=gaps[:3],
                datasets=datasets,
                domain=intent.domain or intent.topic,
            ),
            system="You are a research paper writer. Output raw LaTeX only.",
        )
        content  = _strip_markdown_fences(content)
        warnings = _validate_latex_section(content, "methodology")
        return SectionDraft(name="methodology", content=content, required=True, warnings=warnings)
    except Exception as e:
        return SectionDraft(
            name="methodology", content="% TODO: Methodology generation failed.",
            required=True, warnings=[str(e)], skipped=True, skip_reason=str(e),
        )


def _gen_conclusion(
    client: OpenAI,
    intent: ResearchIntent,
    gaps: list,
    method_hint: str,
) -> SectionDraft:
    try:
        content  = _call_llm(
            client,
            conclusion_prompt(intent.topic, intent.problem_statement or "", gaps[:2], method_hint),
            system="You are a research paper writer. Output raw LaTeX only.",
        )
        content  = _strip_markdown_fences(content)
        warnings = _validate_latex_section(content, "conclusion")
        return SectionDraft(name="conclusion", content=content, required=True, warnings=warnings)
    except Exception as e:
        return SectionDraft(
            name="conclusion", content="% TODO: Conclusion generation failed.",
            required=True, warnings=[str(e)], skipped=True, skip_reason=str(e),
        )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _assemble_tex(
    intent: ResearchIntent,
    sections: dict[str, SectionDraft],
    bib_inline: bool = False,
) -> str:
    """
    Fills LATEX_DOCUMENT_WRAPPER with generated section content.
    Missing optional sections → empty string (LaTeX handles this gracefully).
    Missing required sections → TODO comment.
    """
    def _get(name: str, fallback: str = "") -> str:
        sec = sections.get(name)
        if sec is None:
            return fallback
        if sec.skipped:
            return f"% TODO: {name} — {sec.skip_reason or 'generation failed'}"
        return sec.content

    first_author = (intent.keywords[0] if intent.keywords else "Author") + " et al."
    title        = intent.topic

    tex = LATEX_DOCUMENT_WRAPPER
    tex = tex.replace("{{title}}",           title)
    tex = tex.replace("{{author}}",          first_author)
    tex = tex.replace("{{abstract}}",        _get("abstract", "% TODO: abstract"))
    tex = tex.replace("{{introduction}}",    _get("introduction", "% TODO: introduction"))
    tex = tex.replace("{{related_work}}",    _get("related_work", "% TODO: related work"))
    tex = tex.replace("{{methodology}}",     _get("methodology", "% TODO: methodology"))
    tex = tex.replace("{{experiments}}",     _get("experiments", "% TODO: fill after running experiments"))
    tex = tex.replace("{{results}}",         _get("results",     "% TODO: fill after running experiments"))
    tex = tex.replace("{{discussion}}",      _get("discussion",  ""))
    tex = tex.replace("{{conclusion}}",      _get("conclusion",  "% TODO: conclusion"))
    tex = tex.replace("{{acknowledgements}}", _get("acknowledgements", ""))

    return tex


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store_draft(pipeline_id: str, result: LatexDraftResult) -> str:
    """
    Stores .tex and .bib to Supabase Storage.
    Returns the storage path of the .tex file.
    """
    try:
        from supabase import create_client
        db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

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

        # Record in latex_drafts table
        slug = re.sub(r"[^a-z0-9]", "_", result.topic.lower())[:30]
        db.table("latex_drafts").insert({
            "pipeline_id":  pipeline_id,
            "version":      result.version,
            "filename":     result.filename,
            "storage_path": tex_path,
            "is_final":     False,
        }).execute()

        logger.info(f"[Module 5] Draft stored: {tex_path}")
        return tex_path

    except Exception as e:
        logger.error(f"[Module 5] Storage failed: {e}")
        return ""


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------

def run_latex_draft(
    intent: ResearchIntent,
    literature: LiteratureResult,
    summarisation: SummarisationResult,
    gap_result: GapAnalysisResult,
    dataset_result: DatasetFetchResult,
    openai_api_key: str,
    template_path: Optional[str] = None,
    pipeline_id: Optional[str] = None,
    store: bool = True,
) -> LatexDraftResult:
    """
    Main entry point for Module 5.

    Args:
        intent          : ResearchIntent (Module 0)
        literature      : LiteratureResult (Module 1)
        summarisation   : SummarisationResult (Module 2)
        gap_result      : GapAnalysisResult (Module 3)
        dataset_result  : DatasetFetchResult (Module 4)
        openai_api_key  : For GPT-4o
        template_path   : Path to .md template file (None = use default)
        pipeline_id     : For versioned storage
        store           : Whether to persist to Supabase

    Returns:
        LatexDraftResult
    """
    client   = OpenAI(api_key=openai_api_key)
    template = load_template(template_path)
    gaps     = gap_result.gaps if gap_result else []
    papers   = literature.q1_papers[:20]   # cap at 20 for context management
    summaries = summarisation.summaries
    datasets  = [d.to_dict() for d in dataset_result.permissive_datasets[:5]]
    clusters  = gap_result.clusters if gap_result else {}

    result = LatexDraftResult(
        pipeline_id=pipeline_id,
        topic=intent.topic,
        tex_content="",
        bib_content="",
        sections={},
        method_name="",
        method_hint="",
    )

    logger.info(f"[Module 5] Drafting paper: '{intent.topic}' | "
                f"{len(papers)} papers | {len(gaps)} gaps")

    # ── Step 1: Method hint ─────────────────────────────────────────────────
    logger.info("[Module 5] Step 1/6: Generating method hint")
    method_name, method_hint = _generate_method_hint(client, intent, gaps)
    result.method_name = method_name
    result.method_hint = method_hint
    logger.info(f"[Module 5] Method: {method_name} — {method_hint}")

    # ── Step 2–6: Generate sections sequentially ────────────────────────────
    logger.info("[Module 5] Step 2/6: Abstract")
    abstract_sec = _gen_abstract(client, intent, gaps, method_hint)
    result.sections["abstract"] = abstract_sec

    logger.info("[Module 5] Step 3/6: Introduction")
    intro_sec = _gen_introduction(client, intent, papers, summaries, gaps)
    result.sections["introduction"] = intro_sec

    logger.info("[Module 5] Step 4/6: Related Work")
    rw_sec = _gen_related_work(client, intent, papers, summaries, clusters)
    result.sections["related_work"] = rw_sec

    logger.info("[Module 5] Step 5/6: Methodology")
    method_sec = _gen_methodology(client, intent, gaps, datasets)
    result.sections["methodology"] = method_sec

    logger.info("[Module 5] Step 6/6: Conclusion")
    conc_sec = _gen_conclusion(client, intent, gaps, method_hint)
    result.sections["conclusion"] = conc_sec

    # ── BibTeX: deterministic — no LLM ──────────────────────────────────────
    result.bib_content = references_prompt(papers)

    # ── Assemble full .tex ───────────────────────────────────────────────────
    result.tex_content = _assemble_tex(intent, result.sections)

    # ── Filename: versioned, slug-based ─────────────────────────────────────
    slug = re.sub(r"[^a-z0-9]", "_", intent.topic.lower())[:30].strip("_")
    result.filename = f"{CURRENT_YEAR}_{slug}_v{result.version}.tex"

    # ── Store ────────────────────────────────────────────────────────────────
    if store and pipeline_id:
        path = _store_draft(pipeline_id, result)
        result.storage_path = path

    logger.info(f"[Module 5] {result.summary()}")
    if result.has_warnings():
        for w in result.warning_summary():
            logger.warning(f"[Module 5] ⚠️  {w}")

    return result
