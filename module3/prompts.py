"""
module3/prompts.py

All LLM prompts for the Gap & Limitation Analysis Agent.

This module has the most intellectually demanding prompts in the system.
The prompts are structured to force the LLM to:
  1. Work from specific paper evidence, not general knowledge
  2. Distinguish between a real gap and a "future work" platitude
  3. Rank gaps by tractability, not just importance
  4. Justify paper inclusion/exclusion explicitly
"""

from __future__ import annotations


def paper_selection_rationale_prompt(
    topic: str,
    paper_titles_and_abstracts: list[dict],
) -> str:
    """
    Forces explicit reasoning about which papers are included and why.
    Run BEFORE gap extraction — establishes which papers are comparable.
    """
    papers_text = "\n\n".join(
        f"[P{i+1}] {p['title']}\n{p['abstract'][:400]}..."
        for i, p in enumerate(paper_titles_and_abstracts)
    )
    return f"""You are evaluating a set of papers for comparative gap analysis on the topic:
"{topic}"

For each paper, decide: INCLUDE (directly addresses this topic) or EXCLUDE (tangential).
Then group the included papers into methodological clusters — papers that share a similar
approach should be in the same cluster.

Papers:
{papers_text}

Output ONLY a JSON object:
{{
  "included": [
    {{
      "id": "P1",
      "title": "<paper title>",
      "reason": "<one sentence: why this paper is directly relevant>",
      "cluster": "<cluster name, e.g. 'attention-based methods' or 'graph approaches'>"
    }}
  ],
  "excluded": [
    {{
      "id": "P3",
      "title": "<paper title>",
      "reason": "<one sentence: why this paper is too tangential>"
    }}
  ]
}}"""


def gap_extraction_prompt(
    topic: str,
    papers_by_cluster: dict,
    summaries: list[dict],
) -> str:
    """
    The core gap extraction prompt.
    Papers are presented by cluster to force comparative reasoning.
    """
    cluster_text = ""
    for cluster_name, paper_ids in papers_by_cluster.items():
        cluster_text += f"\n### Cluster: {cluster_name}\n"
        for pid in paper_ids:
            summary = next((s for s in summaries if s.get("id") == pid), {})
            cluster_text += (
                f"  [{pid}] {summary.get('title', '')}\n"
                f"    Improvement: {summary.get('improvement', '')}\n"
                f"    Limitation: {summary.get('limitation', '')}\n"
                f"    Datasets: {summary.get('datasets', '')}\n\n"
            )

    return f"""You are performing a systematic gap analysis on the research topic:
"{topic}"

Below are the included papers, grouped by methodological cluster.
For each cluster, compare papers against each other and against other clusters.

{cluster_text}

Identify SPECIFIC gaps. A gap must meet ALL of these criteria:
  - It is supported by at least one paper's stated limitation or missing evaluation
  - It is NOT already addressed by another paper in the set
  - It is specific enough to motivate a concrete experiment

Do NOT include:
  - Generic statements like "more research is needed"
  - Gaps that are purely about scale (e.g. "test on larger datasets")
  - Gaps already addressed by a paper in this set

Output ONLY a JSON object:
{{
  "gaps": [
    {{
      "id": "G1",
      "title": "<short gap name, 5-8 words>",
      "description": "<specific description of what is missing, 2-3 sentences>",
      "evidence": ["P1", "P3"],
      "cluster_affected": "<cluster name>",
      "gap_type": "<one of: evaluation | method | dataset | reproducibility | generalisation>",
      "tractability": "<one of: high | medium | low>",
      "tractability_reason": "<one sentence: why this is tractable or not for a single research project>",
      "suggested_experiment": "<one sentence: what experiment would directly address this gap>"
    }}
  ]
}}"""


def gap_ranking_prompt(gaps_json: str, topic: str) -> str:
    """
    Takes the extracted gaps and produces a final ranked list.
    Ranking criteria: evidence strength × tractability × novelty.
    """
    return f"""You are ranking research gaps for the topic: "{topic}"

Here are the identified gaps:
{gaps_json}

Rank these gaps for a researcher planning a new paper. Prioritise gaps that:
  1. Have strong evidence (multiple papers acknowledge it)
  2. Are tractable for a single research project (not requiring huge compute)
  3. Would produce a novel contribution (not just incremental improvement)

Output ONLY a JSON object:
{{
  "ranked_gaps": [
    {{
      "rank": 1,
      "gap_id": "G1",
      "priority_score": 0.0,
      "priority_reason": "<one sentence: why this is the top priority gap>"
    }}
  ],
  "recommended_focus": "<Which gap or combination of gaps should this researcher address, and why. 3-5 sentences.>"
}}"""


def gap_report_md_template(
    topic: str,
    gaps: list[dict],
    ranked: list[dict],
    recommended_focus: str,
    included_papers: list[dict],
    excluded_papers: list[dict],
) -> str:
    """
    Renders the final gap report as markdown.
    Pure Python template — no LLM call.
    """
    lines = [
        f"# Gap & Limitation Analysis — {topic}\n",
        f"_Analysed {len(included_papers)} papers · {len(gaps)} gaps identified_\n",
        "---\n",
        "## Recommended Research Focus\n",
        f"{recommended_focus}\n",
        "---\n",
        "## Ranked Gaps\n",
    ]

    # Build gap lookup
    gap_map = {g["id"]: g for g in gaps}

    for entry in ranked:
        gid  = entry["gap_id"]
        gap  = gap_map.get(gid, {})
        rank = entry["rank"]
        score = entry.get("priority_score", "")
        score_str = f" · Score: {score:.2f}" if isinstance(score, float) else ""

        lines += [
            f"### #{rank} — {gap.get('title', gid)}{score_str}\n",
            f"**Type:** `{gap.get('gap_type', '')}` · "
            f"**Tractability:** `{gap.get('tractability', '')}`\n\n",
            f"{gap.get('description', '')}\n\n",
            f"**Evidence:** {', '.join(gap.get('evidence', []))}\n\n",
            f"**Suggested experiment:** _{gap.get('suggested_experiment', '')}_\n\n",
            f"**Why prioritised:** {entry.get('priority_reason', '')}\n",
            "\n---\n",
        ]

    lines += [
        "## Paper Selection Rationale\n",
        f"### Included ({len(included_papers)} papers)\n",
    ]
    for p in included_papers:
        lines.append(f"- **[{p['id']}]** {p['title']} — _{p['reason']}_\n")

    if excluded_papers:
        lines += [
            f"\n### Excluded ({len(excluded_papers)} papers)\n",
        ]
        for p in excluded_papers:
            lines.append(f"- **[{p['id']}]** {p['title']} — _{p['reason']}_\n")

    return "\n".join(lines)
