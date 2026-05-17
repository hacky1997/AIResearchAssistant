"""
module0/gateway.py

Input Gateway — the entry point for every research session.

Responsibilities:
  1. Accept raw user input (or None)
  2. Score specificity — reject inputs that are too broad before wasting API calls
  3. If input is borderline/broad — run a clarification dialogue
  4. If no input — run the topic inference agent (suggests trending topics)
  5. Emit a validated ResearchIntent

Design rules:
  - No LLM call happens unless the input actually needs one
  - All LLM calls use structured output (JSON) so parsing never fails silently
  - Clarification is a max-2-round dialogue, not an infinite loop
  - The inference agent proposes exactly 3-5 options; user picks one
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Optional

from openai import OpenAI

from core.models import InputSource, ResearchIntent, SpecificityLevel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CURRENT_YEAR = datetime.now().year
YEAR_FROM    = CURRENT_YEAR - 4

# Topics that are unambiguously too broad to search usefully
_BROAD_PATTERNS = re.compile(
    r"^(ai|ml|machine learning|deep learning|data science|computer science|"
    r"nlp|natural language processing|computer vision|robotics|"
    r"reinforcement learning|neural networks?|llm|large language models?)$",
    re.IGNORECASE,
)

# Minimum word count for a topic to be considered non-trivial
_MIN_TOPIC_WORDS = 3


# ---------------------------------------------------------------------------
# Specificity scorer (rule-based first, LLM second — saves tokens)
# ---------------------------------------------------------------------------

def _rule_based_specificity(topic: str) -> Optional[SpecificityLevel]:
    """
    Fast rule-based check. Returns a level if it can decide, None if uncertain.
    Uncertain inputs go to the LLM scorer.
    """
    cleaned = topic.strip().lower()

    if _BROAD_PATTERNS.match(cleaned):
        return SpecificityLevel.TOO_BROAD

    word_count = len(cleaned.split())
    if word_count < _MIN_TOPIC_WORDS:
        return SpecificityLevel.TOO_BROAD

    # Signals of precision: method name, dataset name, comparison phrasing
    precision_signals = [
        r"\b(using|via|with|for|on|in)\b",   # "X for Y" is usually specific
        r"\b(vs\.?|versus|compared to)\b",    # comparison framing
        r"\b(fine.?tun|transfer learn|zero.?shot|few.?shot)\b",
        r"\b(bert|gpt|llama|mistral|transformer|diffusion|gan|vae)\b",
        r"\b(medical|clinical|financial|legal|scientific)\b",
    ]
    if any(re.search(p, cleaned) for p in precision_signals):
        return SpecificityLevel.PRECISE

    return None  # uncertain — send to LLM


def score_specificity(client: OpenAI, topic: str) -> SpecificityLevel:
    """
    Returns the specificity level of a research topic.
    Uses rules first; falls back to GPT-4o-mini (cheap) only when uncertain.
    """
    rule_result = _rule_based_specificity(topic)
    if rule_result is not None:
        return rule_result

    prompt = f"""You are evaluating whether a research topic is specific enough
to yield a focused academic literature search.

Topic: "{topic}"

Classify it as one of:
- "too_broad"   : Single-word or field-level topics. A search would return thousands of irrelevant papers.
- "acceptable"  : Clear problem area. A targeted search would return useful results.
- "precise"     : Specifies a method, dataset, or narrow problem. Highly focused search possible.

Respond with ONLY a JSON object: {{"level": "<too_broad|acceptable|precise>", "reason": "<one sentence>"}}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        data = json.loads(response.choices[0].message.content)
        return SpecificityLevel(data["level"])
    except (json.JSONDecodeError, KeyError, ValueError):
        # If the LLM gives us garbage, default to acceptable and proceed
        return SpecificityLevel.ACCEPTABLE


# ---------------------------------------------------------------------------
# Clarification agent — sharpens a broad or acceptable topic
# ---------------------------------------------------------------------------

def _clarify_topic(client: OpenAI, raw_topic: str) -> dict:
    """
    Runs a single clarification turn. Returns structured refinement.
    Called at most twice before we accept what we have.
    """
    prompt = f"""A researcher has given this topic for a literature review:
"{raw_topic}"

This is somewhat broad. Ask exactly 3 targeted clarifying questions that, when answered,
would allow you to narrow this to a precise research topic suitable for academic search.

Questions should cover: (1) the specific problem or gap they want to address,
(2) the method or approach domain, (3) the application area or dataset context.

Respond with ONLY a JSON object:
{{
  "questions": ["question1", "question2", "question3"],
  "example_refined_topic": "<what the topic might become after clarification>"
}}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        response_format={"type": "json_object"},
    )

    return json.loads(response.choices[0].message.content)


def _build_refined_intent(client: OpenAI, raw_topic: str, qa_pairs: list[dict]) -> ResearchIntent:
    """
    Given original topic + Q&A clarification pairs, produce a structured ResearchIntent.
    """
    qa_text = "\n".join(f"Q: {p['q']}\nA: {p['a']}" for p in qa_pairs)

    prompt = f"""You are building a structured research intent from a clarification dialogue.

Original topic: "{raw_topic}"

Clarification Q&A:
{qa_text}

Extract and output ONLY a JSON object with these fields:
{{
  "topic": "<refined 1-sentence topic>",
  "domain": "<academic domain, e.g. 'natural language processing'>",
  "sub_domain": "<specific sub-field, e.g. 'low-resource machine translation'>",
  "problem_statement": "<the specific problem being addressed, 1 sentence>",
  "keywords": ["kw1", "kw2", "kw3", "kw4", "kw5"]
}}

Keywords should be suitable for use in Semantic Scholar and arXiv searches."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    data = json.loads(response.choices[0].message.content)

    return ResearchIntent(
        topic=data["topic"],
        domain=data.get("domain"),
        sub_domain=data.get("sub_domain"),
        problem_statement=data.get("problem_statement"),
        keywords=data.get("keywords", []),
        source=InputSource.CLARIFIED,
        specificity=SpecificityLevel.PRECISE,
        year_from=YEAR_FROM,
        year_to=CURRENT_YEAR,
    )


# ---------------------------------------------------------------------------
# Inference agent — proposes topics when user gives nothing
# ---------------------------------------------------------------------------

def _infer_topics(client: OpenAI, domain_hint: Optional[str] = None) -> list[dict]:
    """
    Suggests 4 candidate research topics based on current trends.
    If domain_hint is provided, scopes suggestions to that area.
    """
    scope = f"in the area of {domain_hint}" if domain_hint else "across AI/ML/CS"

    prompt = f"""Suggest 4 specific, currently active research topics {scope} that:
- Have strong publication activity in 2022–2026
- Have open problems suitable for a new research paper
- Are specific enough to yield a focused literature search

For each topic, provide a one-sentence problem statement and 4 search keywords.

Respond with ONLY a JSON object:
{{
  "suggestions": [
    {{
      "topic": "<specific topic name>",
      "domain": "<academic domain>",
      "sub_domain": "<sub-field>",
      "problem_statement": "<one sentence describing the open problem>",
      "keywords": ["kw1", "kw2", "kw3", "kw4"],
      "why_now": "<one sentence on why this is active/relevant in 2024-2026>"
    }}
  ]
}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        response_format={"type": "json_object"},
    )

    data = json.loads(response.choices[0].message.content)
    return data.get("suggestions", [])


# ---------------------------------------------------------------------------
# Main gateway function
# ---------------------------------------------------------------------------

def run_input_gateway(
    client: OpenAI,
    raw_input: Optional[str] = None,
    domain_hint: Optional[str] = None,
    interactive: bool = True,
) -> ResearchIntent:
    """
    Main entry point for Module 0.

    Args:
        client       : Initialised OpenAI client (or compatible)
        raw_input    : The user's topic/idea string, or None
        domain_hint  : Optional domain hint used when inferring topics
        interactive  : If True, prints prompts and reads stdin for clarification.
                       Set False in tests / API contexts.

    Returns:
        A validated ResearchIntent ready for Module 1.
    """

    # ── Path A: No input given ──────────────────────────────────────────────
    if not raw_input or not raw_input.strip():
        print("\n[Module 0] No topic provided. Running topic inference...\n")
        suggestions = _infer_topics(client, domain_hint)

        print("Here are 4 active research areas you could pursue:\n")
        for i, s in enumerate(suggestions, 1):
            print(f"  [{i}] {s['topic']}")
            print(f"      {s['problem_statement']}")
            print(f"      Why now: {s['why_now']}\n")

        if not interactive:
            # In non-interactive mode, return the first suggestion
            s = suggestions[0]
            return ResearchIntent(
                topic=s["topic"],
                domain=s.get("domain"),
                sub_domain=s.get("sub_domain"),
                problem_statement=s.get("problem_statement"),
                keywords=s.get("keywords", []),
                source=InputSource.INFERRED,
                specificity=SpecificityLevel.PRECISE,
                year_from=YEAR_FROM,
                year_to=CURRENT_YEAR,
            )

        choice = input("Enter a number to select, or type your own topic: ").strip()

        if choice.isdigit() and 1 <= int(choice) <= len(suggestions):
            s = suggestions[int(choice) - 1]
            return ResearchIntent(
                topic=s["topic"],
                domain=s.get("domain"),
                sub_domain=s.get("sub_domain"),
                problem_statement=s.get("problem_statement"),
                keywords=s.get("keywords", []),
                source=InputSource.INFERRED,
                specificity=SpecificityLevel.PRECISE,
                year_from=YEAR_FROM,
                year_to=CURRENT_YEAR,
            )
        else:
            # User typed something — recurse with that as input
            return run_input_gateway(client, raw_input=choice, interactive=interactive)

    # ── Path B: Input given — score specificity ─────────────────────────────
    topic = raw_input.strip()
    print(f"\n[Module 0] Evaluating topic: \"{topic}\"")

    specificity = score_specificity(client, topic)
    print(f"[Module 0] Specificity: {specificity.value}")

    # ── Path B1: Too broad — clarify ────────────────────────────────────────
    if specificity == SpecificityLevel.TOO_BROAD:
        print("\n[Module 0] Topic is too broad for a focused literature search.")
        print("           Running clarification (max 2 rounds)...\n")

        qa_pairs = []
        for round_num in range(1, 3):  # max 2 rounds
            clarification = _clarify_topic(client, topic)
            questions = clarification["questions"]

            print(f"  Round {round_num} — please answer these questions:\n")
            for q in questions:
                if interactive:
                    answer = input(f"  Q: {q}\n  A: ").strip()
                else:
                    answer = "[skipped in non-interactive mode]"
                qa_pairs.append({"q": q, "a": answer})
                print()

            # After answers, re-score with the full Q&A context
            # Build a quick combined topic string for re-scoring
            combined = topic + " " + " ".join(p["a"] for p in qa_pairs)
            new_specificity = score_specificity(client, combined)

            if new_specificity != SpecificityLevel.TOO_BROAD:
                print(f"[Module 0] Topic refined to: {new_specificity.value}\n")
                break

        return _build_refined_intent(client, topic, qa_pairs)

    # ── Path B2: Acceptable — light clarification or proceed ────────────────
    if specificity == SpecificityLevel.ACCEPTABLE:
        if interactive:
            print("\n[Module 0] Topic is acceptable. One optional refinement question:\n")
            clarification = _clarify_topic(client, topic)
            print(f"  {clarification['questions'][0]}")
            print(f"  (Press Enter to skip, or type an answer)\n")
            answer = input("  A: ").strip()
            if answer:
                qa_pairs = [{"q": clarification["questions"][0], "a": answer}]
                return _build_refined_intent(client, topic, qa_pairs)

        # No answer or non-interactive — build intent from topic alone
        return _build_from_topic_only(client, topic, specificity)

    # ── Path B3: Precise — build intent directly ────────────────────────────
    return _build_from_topic_only(client, topic, specificity)


def _build_from_topic_only(
    client: OpenAI, topic: str, specificity: SpecificityLevel
) -> ResearchIntent:
    """
    Extract structured intent from a topic string without clarification dialogue.
    """
    prompt = f"""Extract structured research metadata from this topic:
"{topic}"

Respond with ONLY a JSON object:
{{
  "topic": "<cleaned, specific topic>",
  "domain": "<academic domain>",
  "sub_domain": "<specific sub-field, or null>",
  "problem_statement": "<one sentence describing the core problem, or null>",
  "keywords": ["kw1", "kw2", "kw3", "kw4", "kw5"]
}}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    data = json.loads(response.choices[0].message.content)

    return ResearchIntent(
        topic=data["topic"],
        domain=data.get("domain"),
        sub_domain=data.get("sub_domain"),
        problem_statement=data.get("problem_statement"),
        keywords=data.get("keywords", []),
        source=InputSource.USER_PROVIDED,
        specificity=specificity,
        year_from=YEAR_FROM,
        year_to=CURRENT_YEAR,
    )
