"""
core/models.py

Shared data contracts for the AI Research Assistant.
Every module receives and/or returns these models.
Nothing downstream should depend on raw dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class InputSource(str, Enum):
    USER_PROVIDED = "user_provided"   # user gave a topic explicitly
    INFERRED      = "inferred"        # system proposed, user confirmed
    CLARIFIED     = "clarified"       # user gave topic but it needed sharpening


class SpecificityLevel(str, Enum):
    TOO_BROAD   = "too_broad"    # e.g. "AI", "machine learning"
    ACCEPTABLE  = "acceptable"   # clear enough to search
    PRECISE     = "precise"      # has method + domain + problem


@dataclass
class ResearchIntent:
    """
    The output of Module 0. This is the input contract for all downstream modules.

    Every field that is None means the downstream module must handle its absence
    gracefully — never assume it is populated.
    """

    # Core topic — always populated after Module 0 completes
    topic: str

    # Optional refinements
    domain: Optional[str]           # e.g. "natural language processing"
    sub_domain: Optional[str]       # e.g. "low-resource machine translation"
    problem_statement: Optional[str] # e.g. "improving translation for endangered languages"
    keywords: list[str]             = field(default_factory=list)

    # Provenance
    source: InputSource             = InputSource.USER_PROVIDED
    specificity: SpecificityLevel   = SpecificityLevel.ACCEPTABLE

    # Year range for literature search (set by Module 0, can be overridden later)
    year_from: int                  = 2022
    year_to:   int                  = 2026

    # Preferred venues if user stated any (may be empty)
    preferred_venues: list[str]     = field(default_factory=list)

    def to_search_query(self) -> str:
        """
        Returns the best query string for Semantic Scholar / arXiv.
        Prefers sub_domain + problem_statement if available.
        """
        parts = []
        if self.sub_domain:
            parts.append(self.sub_domain)
        elif self.domain:
            parts.append(self.domain)
        else:
            parts.append(self.topic)

        if self.problem_statement:
            parts.append(self.problem_statement)

        return " ".join(parts)

    def summary(self) -> str:
        lines = [f"Topic      : {self.topic}"]
        if self.domain:
            lines.append(f"Domain     : {self.domain}")
        if self.sub_domain:
            lines.append(f"Sub-domain : {self.sub_domain}")
        if self.problem_statement:
            lines.append(f"Problem    : {self.problem_statement}")
        if self.keywords:
            lines.append(f"Keywords   : {', '.join(self.keywords)}")
        lines.append(f"Year range : {self.year_from}–{self.year_to}")
        lines.append(f"Source     : {self.source.value}")
        lines.append(f"Specificity: {self.specificity.value}")
        return "\n".join(lines)
