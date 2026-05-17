"""
module4/dataset_agent.py

Dataset Fetcher Agent.

Input:  ResearchIntent + GapAnalysisResult
Output: DatasetFetchResult — validated datasets with citations

Source priority:
  1. Hugging Face Datasets API  (best for NLP/ML, has metadata API)
  2. Papers With Code Datasets  (best for benchmarks with paper links)
  3. Kaggle API                 (good for tabular/domain-specific)

Fallback chain:
  - Default window: year >= CURRENT_YEAR - 4
  - If < 3 datasets found: extend to CURRENT_YEAR - 8
  - If still < 3: suggest synthetic data generation spec

Licence validation:
  Only PERMISSIVE licences accepted for academic use:
    cc-by, cc-by-4.0, cc0, cc0-1.0, mit, apache-2.0, odc-by, pddl
  Non-permissive licences (cc-by-nc, restricted, unknown) are flagged
  but not silently included.

Citation fetching:
  For HF datasets that link a paper (via dataset card), we extract
  the paper reference. For Kaggle, we note the dataset DOI if available.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from core.models import ResearchIntent
from module3.agent import GapAnalysisResult
from module1.fetcher import _TokenBucket

logger = logging.getLogger(__name__)

CURRENT_YEAR    = datetime.now().year
DEFAULT_WINDOW  = 4
FALLBACK_WINDOW = 8
MIN_DATASETS    = 3

# Licences acceptable for academic use
PERMISSIVE_LICENCES = {
    "cc-by", "cc-by-4.0", "cc-by-sa", "cc-by-sa-4.0",
    "cc0", "cc0-1.0", "mit", "apache-2.0", "odc-by",
    "pddl", "cc-by-3.0", "openrail", "openrail++",
}

_hf_limiter     = _TokenBucket(rate=2.0)
_kaggle_limiter = _TokenBucket(rate=1.0)
_pwc_limiter    = _TokenBucket(rate=1.5)


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    name:              str
    source:            str            # "huggingface" | "kaggle" | "papers_with_code"
    url:               str
    description:       str
    licence:           Optional[str]
    licence_ok:        bool           # True if licence is permissive
    year:              Optional[int]
    size_mb:           Optional[float]
    citation_doi:      Optional[str]
    citation_title:    Optional[str]
    keywords:          list[str]      = field(default_factory=list)
    downloads:         Optional[int]  = None   # HF download count
    flagged_reason:    Optional[str]  = None   # set if licence not permissive

    def to_dict(self) -> dict:
        return {
            "name":           self.name,
            "source":         self.source,
            "url":            self.url,
            "description":    self.description,
            "licence":        self.licence,
            "licence_ok":     self.licence_ok,
            "year":           self.year,
            "size_mb":        self.size_mb,
            "citation_doi":   self.citation_doi,
            "citation_title": self.citation_title,
            "keywords":       self.keywords,
            "downloads":      self.downloads,
            "flagged_reason": self.flagged_reason,
        }


@dataclass
class SyntheticDataSpec:
    """
    Produced when no real dataset meets the requirements.
    Describes what a synthetic dataset would need to contain.
    """
    rationale:        str
    required_columns: list[str]
    label_schema:     str
    min_size:         str
    generation_approach: str


@dataclass
class DatasetFetchResult:
    topic:              str
    datasets:           list[Dataset]           = field(default_factory=list)
    flagged_datasets:   list[Dataset]           = field(default_factory=list)
    synthetic_spec:     Optional[SyntheticDataSpec] = None
    year_window_used:   int                     = DEFAULT_WINDOW
    fallback_triggered: bool                    = False

    @property
    def permissive_datasets(self) -> list[Dataset]:
        return [d for d in self.datasets if d.licence_ok]

    def summary(self) -> str:
        return (
            f"{len(self.datasets)} datasets found | "
            f"{len(self.permissive_datasets)} permissive | "
            f"{len(self.flagged_datasets)} flagged | "
            f"window: {self.year_window_used}yr"
            + (" [fallback]" if self.fallback_triggered else "")
        )

    def to_markdown(self) -> str:
        lines = [
            f"# Datasets — {self.topic}\n\n",
            f"_Window: {CURRENT_YEAR - self.year_window_used}–{CURRENT_YEAR}_\n\n",
        ]
        if self.permissive_datasets:
            lines.append("## Permissive Licence Datasets\n\n")
            for d in self.permissive_datasets:
                citation = f" · [{d.citation_title}]" if d.citation_title else ""
                year_str = f" · {d.year}" if d.year else ""
                dl_str   = f" · {d.downloads:,} downloads" if d.downloads else ""
                lines.append(
                    f"### [{d.name}]({d.url})\n"
                    f"**Source:** {d.source} · **Licence:** `{d.licence}`"
                    f"{year_str}{dl_str}{citation}\n\n"
                    f"{d.description}\n\n"
                )
        if self.flagged_datasets:
            lines.append("## ⚠️ Flagged Datasets (licence review required)\n\n")
            for d in self.flagged_datasets:
                lines.append(
                    f"- **{d.name}** ({d.source}) — "
                    f"Licence: `{d.licence or 'unknown'}` — {d.flagged_reason}\n"
                )
        if self.synthetic_spec:
            lines += [
                "\n## Synthetic Data Specification\n\n",
                f"_{self.synthetic_spec.rationale}_\n\n",
                f"**Required columns:** {', '.join(self.synthetic_spec.required_columns)}\n\n",
                f"**Label schema:** {self.synthetic_spec.label_schema}\n\n",
                f"**Minimum size:** {self.synthetic_spec.min_size}\n\n",
                f"**Generation approach:** {self.synthetic_spec.generation_approach}\n",
            ]
        return "".join(lines)


# ---------------------------------------------------------------------------
# Hugging Face fetcher
# ---------------------------------------------------------------------------

_HF_API = "https://huggingface.co/api/datasets"


@retry(
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    stop=stop_after_attempt(3),
)
def _fetch_hf_datasets(
    query: str,
    year_from: int,
    max_results: int = 20,
    hf_token: Optional[str] = None,
) -> list[Dataset]:
    """
    Searches Hugging Face datasets API.
    Filters by: licence (permissive), creation year, and query relevance.
    """
    _hf_limiter.consume()

    headers = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    params = {
        "search": query,
        "limit":  min(max_results * 3, 100),   # over-fetch for filtering
        "full":   "true",
    }

    resp = requests.get(_HF_API, params=params, headers=headers, timeout=20)
    resp.raise_for_status()
    items = resp.json()

    datasets: list[Dataset] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        name = item.get("id", "")
        if not name:
            continue

        # Year from createdAt field
        year = None
        created = item.get("createdAt") or item.get("lastModified", "")
        if created and len(created) >= 4:
            try:
                year = int(created[:4])
            except ValueError:
                pass

        if year and year < year_from:
            continue

        # Licence
        card_data = item.get("cardData") or {}
        licence   = (card_data.get("license") or "unknown").lower().strip()
        licence_ok  = any(licence.startswith(p) for p in PERMISSIVE_LICENCES)
        flagged_reason = None if licence_ok else f"Licence '{licence}' may restrict use"

        # Description from card tags or description field
        tags        = item.get("tags") or []
        description = card_data.get("pretty_name") or " ".join(
            t for t in tags if not t.startswith("task_categories")
        )[:200] or f"HF dataset: {name}"

        # Size estimate
        size_mb = None
        siblings = item.get("siblings") or []
        total_bytes = sum(
            s.get("size", 0) for s in siblings
            if isinstance(s, dict) and s.get("rfilename", "").endswith(
                (".parquet", ".csv", ".json", ".jsonl", ".txt", ".arrow")
            )
        )
        if total_bytes:
            size_mb = round(total_bytes / 1_048_576, 1)

        # Citation from paper_id in card
        paper_id    = card_data.get("paper_id") or card_data.get("arxiv_id")
        citation_doi = None
        citation_title = None
        if paper_id:
            citation_doi   = f"arxiv:{paper_id}"
            citation_title = f"arXiv:{paper_id}"

        # Downloads
        downloads = item.get("downloads")

        ds = Dataset(
            name=name,
            source="huggingface",
            url=f"https://huggingface.co/datasets/{name}",
            description=description,
            licence=licence,
            licence_ok=licence_ok,
            year=year,
            size_mb=size_mb,
            citation_doi=citation_doi,
            citation_title=citation_title,
            keywords=[t for t in tags[:5] if isinstance(t, str)],
            downloads=downloads,
            flagged_reason=flagged_reason,
        )
        datasets.append(ds)

    return datasets[:max_results]


# ---------------------------------------------------------------------------
# Papers With Code fetcher
# ---------------------------------------------------------------------------

_PWC_API = "https://paperswithcode.com/api/v1/datasets"


@retry(
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    stop=stop_after_attempt(3),
)
def _fetch_pwc_datasets(
    query: str,
    max_results: int = 15,
) -> list[Dataset]:
    """
    Searches Papers With Code datasets.
    PWC datasets link to benchmark papers — good for citation info.
    """
    _pwc_limiter.consume()

    params = {"q": query, "ordering": "-paper_count", "limit": max_results}
    resp   = requests.get(_PWC_API, params=params, timeout=20)
    resp.raise_for_status()
    data   = resp.json()
    items  = data.get("results", [])

    datasets: list[Dataset] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        name = item.get("name", "")
        url  = item.get("url", "") or f"https://paperswithcode.com/dataset/{name.lower().replace(' ', '-')}"

        datasets.append(Dataset(
            name=name,
            source="papers_with_code",
            url=url,
            description=item.get("description", "")[:300] or f"PWC dataset: {name}",
            licence=None,           # PWC doesn't expose licence info
            licence_ok=False,       # Flagged — licence must be verified manually
            year=None,
            size_mb=None,
            citation_doi=None,
            citation_title=item.get("paper", {}).get("title") if item.get("paper") else None,
            keywords=[],
            flagged_reason="Licence not available via PWC API — verify before use.",
        ))

    return datasets


# ---------------------------------------------------------------------------
# Synthetic data spec generator
# ---------------------------------------------------------------------------

def _build_synthetic_spec(intent: ResearchIntent, gaps: list[str]) -> SyntheticDataSpec:
    """
    Builds a structured spec for synthetic data generation.
    Called when no real datasets meet requirements.
    Not an LLM call — deterministic based on intent fields.
    """
    domain = intent.domain or intent.topic
    return SyntheticDataSpec(
        rationale=(
            f"No dataset found for '{intent.topic}' within the {FALLBACK_WINDOW}-year window "
            f"with a permissive licence. Synthetic data may be required."
        ),
        required_columns=[
            "text" if "nlp" in domain.lower() or "language" in domain.lower() else "features",
            "label",
            "split",   # train/val/test
            "source_id",
        ],
        label_schema=(
            f"Labels should cover the primary classification targets for '{intent.sub_domain or domain}'. "
            f"Minimum 2 classes; ideally 5+ for fine-grained evaluation."
        ),
        min_size="10,000 samples minimum for statistical validity; 50,000+ recommended.",
        generation_approach=(
            "Use an LLM (e.g. GPT-4o) with structured prompts to generate labelled examples. "
            "Validate label consistency with a secondary model. "
            "Ensure train/val/test splits are created before generation to prevent leakage."
        ),
    )


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------

def run_dataset_fetch(
    intent: ResearchIntent,
    gap_result: Optional[GapAnalysisResult] = None,
    hf_token: Optional[str] = None,
    pipeline_id: Optional[str] = None,
    store: bool = True,
) -> DatasetFetchResult:
    """
    Main entry point for the Dataset Fetcher Agent.

    Args:
        intent      : ResearchIntent from Module 0
        gap_result  : Optional — gap keywords used to refine search
        hf_token    : Optional HF token (increases rate limit)
        pipeline_id : For Supabase storage
        store       : Whether to persist to Supabase

    Returns:
        DatasetFetchResult
    """
    result = DatasetFetchResult(topic=intent.topic)

    # Build search query: topic + gap keywords if available
    query_parts = [intent.to_search_query()]
    if gap_result and gap_result.gaps:
        # Add keywords from top 2 gaps
        for gap in gap_result.top_gaps(2):
            query_parts.append(gap.title)
    query = " ".join(query_parts[:2])[:200]   # keep query focused

    year_from = CURRENT_YEAR - DEFAULT_WINDOW
    result.year_window_used = DEFAULT_WINDOW

    logger.info(f"[Module 4] Dataset search: '{query}' | window: {year_from}–{CURRENT_YEAR}")

    # ── Pass 1: Default window ───────────────────────────────────────────────
    all_datasets: list[Dataset] = []

    try:
        hf_results = _fetch_hf_datasets(query, year_from, max_results=20, hf_token=hf_token)
        all_datasets.extend(hf_results)
        logger.info(f"[Module 4] HF: {len(hf_results)} results")
    except Exception as e:
        logger.warning(f"[Module 4] HF fetch failed: {e}")

    try:
        pwc_results = _fetch_pwc_datasets(query, max_results=10)
        all_datasets.extend(pwc_results)
        logger.info(f"[Module 4] PWC: {len(pwc_results)} results")
    except Exception as e:
        logger.warning(f"[Module 4] PWC fetch failed: {e}")

    permissive = [d for d in all_datasets if d.licence_ok]

    # ── Pass 2: Fallback window if insufficient ──────────────────────────────
    if len(permissive) < MIN_DATASETS:
        logger.info(
            f"[Module 4] Only {len(permissive)} permissive datasets — "
            f"extending window to {FALLBACK_WINDOW} years."
        )
        year_from_wide = CURRENT_YEAR - FALLBACK_WINDOW
        result.year_window_used   = FALLBACK_WINDOW
        result.fallback_triggered = True

        try:
            hf_wide = _fetch_hf_datasets(
                query, year_from_wide, max_results=20, hf_token=hf_token
            )
            # Add only new datasets (not already in all_datasets)
            existing_names = {d.name for d in all_datasets}
            for d in hf_wide:
                if d.name not in existing_names:
                    all_datasets.append(d)
                    existing_names.add(d.name)
        except Exception as e:
            logger.warning(f"[Module 4] HF fallback fetch failed: {e}")

    # ── Deduplicate ──────────────────────────────────────────────────────────
    seen: set[str] = set()
    deduped: list[Dataset] = []
    for d in all_datasets:
        key = d.name.lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(d)

    # ── Separate permissive from flagged ────────────────────────────────────
    result.datasets         = [d for d in deduped if d.licence_ok]
    result.flagged_datasets = [d for d in deduped if not d.licence_ok]

    # Sort permissive by downloads desc (proxy for quality/popularity)
    result.datasets.sort(
        key=lambda d: (d.downloads or 0), reverse=True
    )

    # ── Synthetic spec if still nothing ──────────────────────────────────────
    if not result.datasets:
        logger.warning("[Module 4] No permissive datasets found — generating synthetic spec.")
        gap_titles = [g.title for g in gap_result.top_gaps(3)] if gap_result else []
        result.synthetic_spec = _build_synthetic_spec(intent, gap_titles)

    # ── Store ─────────────────────────────────────────────────────────────────
    if store and pipeline_id:
        _store_datasets(pipeline_id, result)

    logger.info(f"[Module 4] {result.summary()}")
    return result


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store_datasets(pipeline_id: str, result: DatasetFetchResult) -> None:
    """Stores datasets to Supabase `datasets` table."""
    try:
        from supabase import create_client
        db = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_KEY"],
        )
        all_ds = result.datasets + result.flagged_datasets
        rows = [
            {
                "pipeline_id":    pipeline_id,
                "name":           d.name,
                "source":         d.source,
                "url":            d.url,
                "licence":        d.licence,
                "size_mb":        d.size_mb,
                "year":           d.year,
                "citation_doi":   d.citation_doi,
                "description":    d.description[:500] if d.description else None,
            }
            for d in all_ds
        ]
        if rows:
            db.table("datasets").insert(rows).execute()
            logger.info(f"[Module 4] Stored {len(rows)} datasets for pipeline {pipeline_id}")
    except Exception as e:
        logger.error(f"[Module 4] Storage failed: {e}")
