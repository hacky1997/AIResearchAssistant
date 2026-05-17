"""
module1/fetcher.py

Literature fetcher — Semantic Scholar (primary) + arXiv (fallback).

Rate limits (as of 2025):
  Semantic Scholar: 1 req/sec on free tier, 10 req/sec with API key
                    Hard cap: 100 req per 5 minutes without key
  arXiv:            3 req/sec recommended, no auth needed

Design:
  - Token bucket rate limiter (not sleep-based) for Semantic Scholar
  - Tenacity retry with exponential backoff on 429/503
  - arXiv fires automatically if Semantic Scholar returns <min_results
  - CrossRef used for DOI metadata enrichment when fields are missing
  - All results normalised into a single Paper dataclass
"""

from __future__ import annotations

import os
import re
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from urllib.parse import urlencode

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paper dataclass — normalised output from any source
# ---------------------------------------------------------------------------

@dataclass
class Paper:
    title:          str
    abstract:       Optional[str]
    authors:        list[str]
    year:           Optional[int]
    venue:          Optional[str]      # journal or conference name
    issn:           Optional[str]      # used for Q1 validation
    doi:            Optional[str]
    arxiv_id:       Optional[str]
    pdf_url:        Optional[str]
    citation_count: int                = 0
    source:         str                = "unknown"  # "semantic_scholar" | "arxiv"

    # Set by Q1 validator (Module 1b), not by fetcher
    sjr_quartile:   Optional[str]      = None
    is_q1:          Optional[bool]     = None

    def is_within_year_range(self, year_from: int, year_to: int) -> bool:
        if self.year is None:
            return False
        return year_from <= self.year <= year_to

    def to_dict(self) -> dict:
        return {
            "title":          self.title,
            "abstract":       self.abstract,
            "authors":        self.authors,
            "year":           self.year,
            "venue":          self.venue,
            "issn":           self.issn,
            "doi":            self.doi,
            "arxiv_id":       self.arxiv_id,
            "pdf_url":        self.pdf_url,
            "citation_count": self.citation_count,
            "source":         self.source,
            "sjr_quartile":   self.sjr_quartile,
            "is_q1":          self.is_q1,
        }


# ---------------------------------------------------------------------------
# Token bucket rate limiter — thread-safe
# ---------------------------------------------------------------------------

class _TokenBucket:
    """
    Allows `rate` tokens per second.
    Blocks the caller if the bucket is empty.
    """
    def __init__(self, rate: float):
        self._rate      = rate
        self._tokens    = rate
        self._last_fill = time.monotonic()
        self._lock      = threading.Lock()

    def consume(self) -> None:
        with self._lock:
            now   = time.monotonic()
            delta = now - self._last_fill
            self._tokens = min(self._rate, self._tokens + delta * self._rate)
            self._last_fill = now

            if self._tokens < 1:
                wait = (1 - self._tokens) / self._rate
                time.sleep(wait)
                self._tokens = 0
            else:
                self._tokens -= 1


# Shared rate limiters — one per upstream service
_ss_limiter  = _TokenBucket(rate=0.9)   # Semantic Scholar: just under 1/sec
_arxiv_limiter = _TokenBucket(rate=2.5) # arXiv: just under 3/sec


# ---------------------------------------------------------------------------
# Semantic Scholar fetcher
# ---------------------------------------------------------------------------

_SS_BASE = "https://api.semanticscholar.org/graph/v1"

_SS_FIELDS = ",".join([
    "title", "abstract", "authors", "year",
    "venue", "externalIds", "citationCount",
    "openAccessPdf", "publicationVenue",
])


class RateLimitError(Exception):
    """Raised when upstream returns 429 — triggers tenacity retry."""


@retry(
    retry=retry_if_exception_type(RateLimitError),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    stop=stop_after_attempt(5),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _ss_search_page(query: str, offset: int, limit: int, api_key: Optional[str]) -> dict:
    """Single paginated request to Semantic Scholar."""
    _ss_limiter.consume()

    headers = {}
    if api_key:
        headers["x-api-key"] = api_key

    params = {
        "query":  query,
        "offset": offset,
        "limit":  limit,
        "fields": _SS_FIELDS,
    }

    resp = requests.get(
        f"{_SS_BASE}/paper/search",
        params=params,
        headers=headers,
        timeout=30,
    )

    if resp.status_code == 429:
        raise RateLimitError("Semantic Scholar rate limit hit.")
    if resp.status_code >= 500:
        raise RateLimitError(f"Semantic Scholar server error: {resp.status_code}")
    resp.raise_for_status()
    return resp.json()


def _parse_ss_paper(raw: dict) -> Paper:
    """Normalise a Semantic Scholar API result into a Paper."""
    authors = [
        a.get("name", "") for a in raw.get("authors", [])
    ]

    ext_ids  = raw.get("externalIds") or {}
    doi      = ext_ids.get("DOI")
    arxiv_id = ext_ids.get("ArXiv")

    pub_venue = raw.get("publicationVenue") or {}
    issn_list = pub_venue.get("issn") or []
    issn = issn_list[0] if issn_list else None
    venue_name = (
        pub_venue.get("name")
        or raw.get("venue")
        or None
    )

    pdf_url = None
    oap = raw.get("openAccessPdf")
    if isinstance(oap, dict):
        pdf_url = oap.get("url")

    return Paper(
        title=raw.get("title", "").strip(),
        abstract=raw.get("abstract"),
        authors=authors,
        year=raw.get("year"),
        venue=venue_name,
        issn=issn,
        doi=doi,
        arxiv_id=arxiv_id,
        pdf_url=pdf_url,
        citation_count=raw.get("citationCount") or 0,
        source="semantic_scholar",
    )


def fetch_from_semantic_scholar(
    query: str,
    year_from: int,
    year_to: int,
    max_results: int = 50,
    api_key: Optional[str] = None,
) -> list[Paper]:
    """
    Fetches papers from Semantic Scholar.
    Paginates until max_results reached or no more results.
    Filters by year range client-side (SS doesn't support year range in free tier).
    """
    papers: list[Paper] = []
    offset = 0
    page_size = min(100, max_results)  # SS max page size is 100

    while len(papers) < max_results:
        try:
            data = _ss_search_page(query, offset, page_size, api_key)
        except Exception as e:
            logger.error(f"Semantic Scholar fetch failed after retries: {e}")
            break

        raw_list = data.get("data", [])
        if not raw_list:
            break

        for raw in raw_list:
            paper = _parse_ss_paper(raw)
            if paper.is_within_year_range(year_from, year_to):
                papers.append(paper)

        # If we got fewer results than requested, we've exhausted the API
        if len(raw_list) < page_size:
            break

        offset += page_size

    return papers[:max_results]


# ---------------------------------------------------------------------------
# arXiv fetcher (fallback)
# ---------------------------------------------------------------------------

_ARXIV_BASE = "http://export.arxiv.org/api/query"


def _parse_arxiv_entry(entry_text: str) -> Optional[Paper]:
    """Parse a single arXiv Atom entry (raw XML string)."""
    def _extract(tag: str) -> Optional[str]:
        m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", entry_text, re.DOTALL)
        return m.group(1).strip() if m else None

    title    = _extract("title")
    abstract = _extract("summary")
    if not title:
        return None

    # Year from published date
    published = _extract("published") or ""
    year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

    # arXiv ID
    arxiv_id = None
    id_tag = _extract("id")
    if id_tag:
        m = re.search(r"abs/(\d+\.\d+)", id_tag)
        if m:
            arxiv_id = m.group(1)

    # Authors
    authors = re.findall(r"<name>(.*?)</name>", entry_text)

    # PDF URL
    pdf_url = None
    if arxiv_id:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    # arXiv doesn't provide ISSN — venue is always "arXiv preprint"
    return Paper(
        title=title,
        abstract=abstract,
        authors=authors,
        year=year,
        venue="arXiv preprint",
        issn=None,
        doi=None,
        arxiv_id=arxiv_id,
        pdf_url=pdf_url,
        citation_count=0,
        source="arxiv",
    )


@retry(
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(4),
)
def fetch_from_arxiv(
    query: str,
    year_from: int,
    year_to: int,
    max_results: int = 30,
) -> list[Paper]:
    """
    Fetches papers from arXiv using their public Atom API.
    No authentication needed.
    arXiv preprints won't have Q1 validation — they are flagged appropriately.
    """
    _arxiv_limiter.consume()

    params = {
        "search_query": f"all:{query}",
        "start":        0,
        "max_results":  max_results * 2,  # fetch extra to compensate for year filtering
        "sortBy":       "submittedDate",
        "sortOrder":    "descending",
    }

    resp = requests.get(_ARXIV_BASE, params=params, timeout=30)
    resp.raise_for_status()

    # Parse Atom XML — avoid XML library dependency, use regex on well-known structure
    entries = re.split(r"<entry>", resp.text)[1:]  # split on entry tags

    papers: list[Paper] = []
    for entry in entries:
        paper = _parse_arxiv_entry(entry)
        if paper and paper.is_within_year_range(year_from, year_to):
            papers.append(paper)
        if len(papers) >= max_results:
            break

    return papers


# ---------------------------------------------------------------------------
# CrossRef enricher — fills missing ISSN / DOI from title lookup
# ---------------------------------------------------------------------------

_CROSSREF_BASE = "https://api.crossref.org/works"
_crossref_limiter = _TokenBucket(rate=2.0)


def enrich_with_crossref(paper: Paper) -> Paper:
    """
    Attempts to fill in missing ISSN or DOI via CrossRef title lookup.
    Modifies paper in-place. Returns the same paper.
    Only called when both issn and doi are None.
    """
    if paper.issn and paper.doi:
        return paper
    if not paper.title:
        return paper

    _crossref_limiter.consume()

    try:
        params = {
            "query.title": paper.title,
            "rows":        1,
            "select":      "DOI,ISSN,container-title",
        }
        resp = requests.get(_CROSSREF_BASE, params=params, timeout=15)
        resp.raise_for_status()
        items = resp.json().get("message", {}).get("items", [])
        if not items:
            return paper

        hit = items[0]
        if not paper.doi:
            paper.doi = hit.get("DOI")
        if not paper.issn:
            issns = hit.get("ISSN", [])
            paper.issn = issns[0] if issns else None
        if not paper.venue:
            container = hit.get("container-title", [])
            paper.venue = container[0] if container else None

    except Exception as e:
        logger.debug(f"CrossRef enrichment failed for '{paper.title[:50]}': {e}")

    return paper
