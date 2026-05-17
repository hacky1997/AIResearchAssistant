"""
module5/prompts.py

LLM prompts for the LaTeX Draft Agent.

One prompt per paper section. Each prompt:
  - Receives only the context it needs (not the entire pipeline dump)
  - Specifies exact LaTeX output format
  - Has a word count target
  - Forbids specific failure modes (hallucinated citations, vague claims)

Critical rules enforced across ALL section prompts:
  1. Citations must use \\cite{key} — key is the paper DOI slug, never invented
  2. No claim without a citation (except common knowledge)
  3. No future-tense claims about results that haven't been obtained yet
  4. Output is raw LaTeX — no markdown, no fences, no preamble text
"""

from __future__ import annotations

from module1.fetcher import Paper
from module2.agent import PaperSummary
from module3.agent import Gap


# ---------------------------------------------------------------------------
# Shared citation key builder
# ---------------------------------------------------------------------------

def _cite_key(paper: Paper) -> str:
    """
    Builds a stable BibTeX citation key from paper metadata.
    Format: firstauthorYEARfirstword
    e.g. smith2023efficient

    Handles both "Smith, John" (comma-separated) and "John Smith" formats.
    """
    import re as _re
    raw_author = (paper.authors[0] if paper.authors else "unknown")
    # "Smith, John" → take before comma; "John Smith" → take last token
    if "," in raw_author:
        first_author = raw_author.split(",")[0].strip().lower()
    else:
        first_author = raw_author.split()[-1].lower()

    # Strip non-alphanumeric from author portion too
    first_author = _re.sub(r"[^a-z0-9]", "", first_author)
    year       = str(paper.year or "0000")
    first_word = (paper.title.split()[0] if paper.title else "paper").lower()
    first_word = _re.sub(r"[^a-z0-9]", "", first_word)
    return f"{first_author}{year}{first_word}"


def _papers_context(papers: list[Paper], summaries: list[PaperSummary]) -> str:
    """
    Builds a compact context block listing papers with their cite keys.
    Used in multiple section prompts.
    """
    summary_map = {s.paper.title: s for s in summaries}
    lines = []
    for p in papers:
        key     = _cite_key(p)
        summary = summary_map.get(p.title)
        contrib = summary.one_liner if summary else (p.abstract or "")[:200]
        lines.append(f"  \\cite{{{key}}} — {contrib[:150]}")
    return "\n".join(lines)


def _gaps_context(gaps: list[Gap]) -> str:
    """Compact gap listing for prompt context."""
    return "\n".join(
        f"  [{g.id}] {g.title}: {g.description[:200]}"
        for g in gaps[:5]
    )


# ---------------------------------------------------------------------------
# Section prompts
# ---------------------------------------------------------------------------

def abstract_prompt(
    topic: str,
    problem_statement: str,
    top_gaps: list[Gap],
    proposed_method_hint: str,
) -> str:
    gap_str = "; ".join(g.title for g in top_gaps[:2])
    return f"""Write the Abstract section of a research paper in LaTeX.

Topic: {topic}
Problem: {problem_statement}
Key gaps addressed: {gap_str}
Proposed approach hint: {proposed_method_hint}

Rules:
- 150–250 words
- Structure: motivation → gap → proposed method → key result claim (use "we expect" not "we show") → significance
- No \\cite{{}} in abstract
- No bullet points — flowing prose only
- Output raw LaTeX paragraph text only — no \\section, no \\begin

Output ONLY the abstract text, nothing else."""


def introduction_prompt(
    topic: str,
    problem_statement: str,
    papers: list[Paper],
    summaries: list[PaperSummary],
    top_gaps: list[Gap],
) -> str:
    papers_ctx = _papers_context(papers[:8], summaries)
    gaps_ctx   = _gaps_context(top_gaps[:3])
    return f"""Write the Introduction section of a research paper in LaTeX.

Topic: {topic}
Problem statement: {problem_statement}

Available citations (use \\cite{{key}} exactly as shown):
{papers_ctx}

Key gaps to motivate:
{gaps_ctx}

Rules:
- 400–600 words
- Structure: broad motivation (2-3 sentences) → specific problem → what prior work does → 
  what prior work misses (cite the gaps) → what this paper proposes → contributions list
- End with: "The rest of this paper is organised as follows..."
- Contributions must be a \\begin{{itemize}} list of 3-4 specific, falsifiable claims
- Use \\cite{{}} only for keys listed above — never invent citation keys
- Output: \\section{{Introduction}} followed by the section content in LaTeX

Output ONLY the LaTeX for this section."""


def related_work_prompt(
    topic: str,
    papers: list[Paper],
    summaries: list[PaperSummary],
    clusters: dict[str, list[str]],
) -> str:
    papers_ctx = _papers_context(papers, summaries)
    cluster_str = "\n".join(
        f"  {name}: {', '.join(ids)}" for name, ids in clusters.items()
    )
    return f"""Write the Related Work section of a research paper in LaTeX.

Topic: {topic}

Papers grouped by methodological cluster:
{cluster_str}

Available citations:
{papers_ctx}

Rules:
- 500–800 words
- One \\subsection{{}} per cluster (use cluster names as subsection titles)
- Each subsection: describe what this cluster of work does, its strengths, and its shared limitation
- End with a paragraph explaining how the proposed work differs from ALL clusters
- Every claim about a paper must use \\cite{{}} from the list above
- Do not simply enumerate papers — synthesise each cluster into a coherent narrative
- Output: \\section{{Related Work}} followed by content

Output ONLY the LaTeX for this section."""


def methodology_prompt(
    topic: str,
    problem_statement: str,
    top_gaps: list[Gap],
    datasets: list[dict],
    domain: str,
) -> str:
    gap_experiments = "\n".join(
        f"  - {g.suggested_experiment}" for g in top_gaps[:3]
    )
    dataset_str = "\n".join(
        f"  - {d.get('name','')}: {d.get('description','')[:100]}"
        for d in datasets[:3]
    )
    return f"""Write the Methodology section of a research paper in LaTeX.

Topic: {topic}
Domain: {domain}
Problem: {problem_statement}

Experiments to be addressed (based on gap analysis):
{gap_experiments}

Datasets available:
{dataset_str}

Rules:
- 600–900 words
- Required subsections: \\subsection{{Problem Formulation}}, \\subsection{{Proposed Approach}},
  \\subsection{{Experimental Setup}}, \\subsection{{Evaluation Metrics}}
- Problem Formulation: define the task formally using mathematical notation where appropriate
- Proposed Approach: describe the method step by step — be specific about architecture/algorithm choices
- Experimental Setup: state which datasets, train/val/test splits, hardware assumptions
- Evaluation Metrics: list metrics and justify why each is appropriate for this task
- Write in present tense ("we propose", "the model processes")
- No \\cite{{}} needed unless referencing a specific prior technique by name
- Flag sections that need experiment results with: % TODO: fill after experiments
- Output: \\section{{Methodology}} followed by content

Output ONLY the LaTeX for this section."""


def conclusion_prompt(
    topic: str,
    problem_statement: str,
    top_gaps: list[Gap],
    proposed_method_hint: str,
) -> str:
    gap_str = "; ".join(g.title for g in top_gaps[:2])
    return f"""Write the Conclusion section of a research paper in LaTeX.

Topic: {topic}
Problem: {problem_statement}
Gaps addressed: {gap_str}
Proposed method: {proposed_method_hint}

Rules:
- 200–350 words
- Structure: one-paragraph summary of what was proposed and why →
  one-paragraph on limitations → one-paragraph on future work
- Do NOT claim results — use "we proposed", "we addressed", not "we showed" or "we proved"
- Limitations must be honest and specific (not "more data would help")
- Future work must be concrete (name a specific next experiment or extension)
- No \\cite{{}} unless referencing a directly related future direction
- Output: \\section{{Conclusion}} followed by content

Output ONLY the LaTeX for this section."""


def references_prompt(papers: list[Paper]) -> str:
    """
    Generates a BibTeX entries block for all cited papers.
    This is deterministic — no LLM call needed.
    Pure Python from paper metadata.
    """
    entries = []
    for p in papers:
        key     = _cite_key(p)
        authors = " and ".join(p.authors[:6]) or "Unknown Authors"
        title   = (p.title or "Unknown Title").replace("{", "\\{").replace("}", "\\}")
        year    = str(p.year or "0000")
        venue   = (p.venue or "Unknown Venue").replace("&", "\\&")
        doi     = p.doi or ""
        url     = p.pdf_url or (f"https://doi.org/{doi}" if doi else "")

        if p.arxiv_id:
            entry = (
                f"@article{{{key},\n"
                f"  author  = {{{authors}}},\n"
                f"  title   = {{{{{title}}}}},\n"
                f"  journal = {{arXiv preprint arXiv:{p.arxiv_id}}},\n"
                f"  year    = {{{year}}},\n"
                f"  url     = {{{url}}}\n"
                f"}}"
            )
        else:
            entry = (
                f"@article{{{key},\n"
                f"  author  = {{{authors}}},\n"
                f"  title   = {{{{{title}}}}},\n"
                f"  journal = {{{venue}}},\n"
                f"  year    = {{{year}}},\n"
                f"  doi     = {{{doi}}},\n"
                f"  url     = {{{url}}}\n"
                f"}}"
            )
        entries.append(entry)

    return "\n\n".join(entries)


# ---------------------------------------------------------------------------
# Method hint generator — used by abstract + conclusion prompts
# A light LLM call that synthesises the top gaps into a proposed method hint
# ---------------------------------------------------------------------------

def proposed_method_hint_prompt(
    topic: str,
    top_gaps: list[Gap],
    domain: str,
) -> str:
    gaps_str = "\n".join(
        f"  - {g.title}: {g.suggested_experiment}"
        for g in top_gaps[:3]
    )
    return f"""Given this research topic and the identified gaps, propose a concise method name
and one-sentence description that would address these gaps.

Topic: {topic}
Domain: {domain}
Top gaps and suggested experiments:
{gaps_str}

Output ONLY a JSON object:
{{
  "method_name": "<short name for the proposed method, e.g. 'ClinicalSparseAttention'>",
  "one_sentence": "<what the method does and what gap it addresses>"
}}"""
