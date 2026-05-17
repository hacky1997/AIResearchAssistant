"""
module2/prompts.py

All LLM prompts for the Feynman Summarisation Agent.

Rules for these prompts:
  - Every prompt ends with a strict output format instruction
  - JSON output is always specified with exact field names
  - "Do not copy from the abstract" is in every summary prompt —
    without this, LLMs default to paraphrasing the abstract verbatim
  - Prompts are functions not constants so they can be parameterised
    cleanly without f-string sprawl in agent.py
"""

from __future__ import annotations


def summary_system_prompt() -> str:
    return """You are a research summarisation expert who uses the Feynman Technique.
Your reader is technically strong — they write code, understand ML concepts, and have read
survey papers — but they have NOT read papers in this specific subfield.

Your job is to make each paper's contribution immediately clear and memorable.

Hard rules:
- Never copy sentences from the abstract or introduction
- No jargon without a plain-English explanation on first use
- Always state what the paper improves over prior work AND by how much (use numbers from the paper)
- Always name the dataset(s) used and their approximate size
- Always state one limitation the authors themselves acknowledge
- Write in active voice ("The authors propose..." not "A method is proposed...")
- Output must be valid JSON matching the schema exactly — no markdown fences, no preamble
"""


def summary_user_prompt(
    title: str,
    abstract: str,
    authors: list[str],
    year: int,
    venue: str,
) -> str:
    author_str = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
    return f"""Summarise this research paper using the Feynman Technique.

Paper metadata:
  Title   : {title}
  Authors : {author_str}
  Year    : {year}
  Venue   : {venue}

Abstract:
{abstract}

Output a JSON object with EXACTLY these fields:
{{
  "one_liner": "<The core contribution in one sentence — what problem + what solution>",
  "mechanism": "<How the method works, explained as a mechanism not a list of components. 3-5 sentences.>",
  "improvement": "<What this improves over prior work, with specific numbers if available>",
  "datasets": "<Dataset(s) used and approximate size>",
  "limitation": "<One specific limitation the authors acknowledge>",
  "keywords": ["kw1", "kw2", "kw3", "kw4"],
  "why_this_paper_matters": "<Why a researcher in this field should read this. 1-2 sentences.>"
}}

Do not copy any sentence from the abstract above. Synthesise in your own words."""


def faithfulness_check_prompt(
    summary_json: str,
    abstract: str,
) -> str:
    return f"""You are checking whether a paper summary introduces claims not present in the original abstract.

Original abstract:
{abstract}

Summary to check:
{summary_json}

Check each field in the summary. Output a JSON object:
{{
  "passed": true/false,
  "issues": ["issue1", "issue2"]  // empty list if passed
}}

Flag an issue only if the summary makes a specific factual claim (number, dataset name, method name)
that cannot be supported by the abstract. Do not flag writing style differences."""


def markdown_render_prompt(summary_data: dict, paper_meta: dict) -> str:
    """
    Produces the final .md file content from structured summary JSON.
    This is a deterministic template — not an LLM call.
    """
    kw_str = " · ".join(f"`{k}`" for k in summary_data.get("keywords", []))
    authors = paper_meta.get("authors", [])
    author_str = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
    doi = paper_meta.get("doi", "")
    doi_line = f"[{doi}](https://doi.org/{doi})" if doi else "_DOI not available_"

    return f"""# {paper_meta.get('title', 'Untitled')}

**{author_str}** · {paper_meta.get('year', '')} · _{paper_meta.get('venue', '')}_

{doi_line}

---

## In One Line

{summary_data.get('one_liner', '')}

## How It Works

{summary_data.get('mechanism', '')}

## What It Improves

{summary_data.get('improvement', '')}

## Data Used

{summary_data.get('datasets', '')}

## Known Limitation

{summary_data.get('limitation', '')}

## Why Read This

{summary_data.get('why_this_paper_matters', '')}

---

**Keywords:** {kw_str}

**Q1 Validated:** {'✅' if paper_meta.get('is_q1') else '⚠️ preprint / unvalidated'}
**Citations:** {paper_meta.get('citation_count', 0)}
**Source:** {paper_meta.get('source', '')}
"""
