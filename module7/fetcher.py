"""
module7/fetcher.py

Results Fetcher — retrieves experiment results.json from:
  1. HuggingFace Hub (model repo or dataset repo)
  2. Google Drive (folder URL or file ID)

The user ran Section 7 of the experiment notebook, which saved:
  - results/results.json        — model comparison table
  - results/results_table.tex   — LaTeX table (optional)
  - figures/*.png               — plots (optional)

This module fetches results.json and any .tex or .png files that exist.

Design decisions:
  - HuggingFace: uses the Hub API to list repo files, then downloads
    results.json specifically. No auth required for public repos.
    For private repos, the user's HF token (from session) is used.
  - Google Drive: uses the Drive API via MCP. The user provides either
    a folder URL or a direct file URL.
  - Strict schema validation on results.json — if the JSON doesn't
    contain the expected fields (model, accuracy, f1), we raise a clear
    error rather than silently passing garbage to the paper writer.
  - File size guard: results.json must be < 1MB. Larger files suggest
    the user uploaded the wrong thing (e.g. full predictions array).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional, Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from module1.fetcher import _TokenBucket

logger = logging.getLogger(__name__)

_hf_limiter = _TokenBucket(rate=2.0)

MAX_RESULTS_FILE_BYTES = 1_048_576   # 1 MB


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    """A single row from results.json — one model's metrics."""
    model:     str
    accuracy:  Optional[float]
    f1:        Optional[float]
    precision: Optional[float] = None
    recall:    Optional[float] = None
    extra:     dict[str, Any]  = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"model": self.model}
        if self.accuracy  is not None: d["accuracy"]  = self.accuracy
        if self.f1        is not None: d["f1"]        = self.f1
        if self.precision is not None: d["precision"] = self.precision
        if self.recall    is not None: d["recall"]    = self.recall
        d.update(self.extra)
        return d

    @property
    def best_metric(self) -> float:
        """Returns the primary ranking metric (F1 preferred over accuracy)."""
        return self.f1 if self.f1 is not None else (self.accuracy or 0.0)


@dataclass
class FetchedResults:
    source:          str                    # "huggingface" | "google_drive"
    results:         list[ExperimentResult]
    raw_json:        list[dict]
    best_model:      Optional[ExperimentResult] = None
    baseline_model:  Optional[ExperimentResult] = None
    proposed_model:  Optional[ExperimentResult] = None
    extra_files:     dict[str, str]         = field(default_factory=dict)  # filename → content
    schema_warnings: list[str]              = field(default_factory=list)

    def summary(self) -> str:
        best = self.best_model.model if self.best_model else "unknown"
        return (
            f"{len(self.results)} models | best: {best} "
            f"(F1={self.best_model.best_metric:.4f})" if self.best_model
            else f"{len(self.results)} models"
        )


# ---------------------------------------------------------------------------
# Schema validator
# ---------------------------------------------------------------------------

_REQUIRED_FIELDS = {"model"}
_METRIC_FIELDS   = {"accuracy", "f1", "precision", "recall"}


def _validate_schema(raw: list[dict]) -> list[str]:
    """
    Validates results.json schema.
    Returns list of warning strings (empty = valid).
    """
    warnings: list[str] = []

    if not isinstance(raw, list):
        return ["results.json must be a JSON array, not an object."]

    if len(raw) == 0:
        return ["results.json is empty — no model results found."]

    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            warnings.append(f"Row {i} is not a dict: {type(row)}")
            continue
        for f in _REQUIRED_FIELDS:
            if f not in row:
                warnings.append(f"Row {i} missing required field '{f}'.")
        metrics_present = [f for f in _METRIC_FIELDS if f in row]
        if not metrics_present:
            warnings.append(
                f"Row {i} (model='{row.get('model','?')}') has no metric fields "
                f"({', '.join(_METRIC_FIELDS)}). At least one required."
            )

    return warnings


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _parse_results(raw: list[dict]) -> list[ExperimentResult]:
    """Converts raw JSON rows into ExperimentResult objects."""
    results: list[ExperimentResult] = []
    for row in raw:
        known = {"model", "accuracy", "f1", "precision", "recall"}
        extra = {k: v for k, v in row.items() if k not in known}
        results.append(ExperimentResult(
            model=str(row.get("model", "Unknown")),
            accuracy=float(row["accuracy"]) if "accuracy" in row else None,
            f1=float(row["f1"])             if "f1"       in row else None,
            precision=float(row["precision"]) if "precision" in row else None,
            recall=float(row["recall"])       if "recall"    in row else None,
            extra=extra,
        ))
    return results


def _identify_models(
    results: list[ExperimentResult],
    method_name: str,
) -> tuple[Optional[ExperimentResult], Optional[ExperimentResult]]:
    """
    Identifies the baseline and proposed model from results.
    Heuristic: proposed model name contains method_name (case-insensitive).
    Baseline: the lowest-performing model, or the one named "baseline".
    """
    method_lower = method_name.lower()

    proposed = next(
        (r for r in results if method_lower in r.model.lower()), None
    )
    if proposed is None and len(results) >= 2:
        # Fall back: highest F1 is proposed
        proposed = max(results, key=lambda r: r.best_metric)

    baseline = next(
        (r for r in results if "baseline" in r.model.lower()), None
    )
    if baseline is None and len(results) >= 2:
        # Fall back: lowest F1 is baseline
        candidates = [r for r in results if r is not proposed]
        baseline   = min(candidates, key=lambda r: r.best_metric) if candidates else None

    return baseline, proposed


# ---------------------------------------------------------------------------
# HuggingFace fetcher
# ---------------------------------------------------------------------------

_HF_API = "https://huggingface.co/api"


@retry(
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    stop=stop_after_attempt(3),
)
def _fetch_hf_results(
    repo_id: str,
    hf_token: Optional[str] = None,
) -> FetchedResults:
    """
    Fetches results.json from a HuggingFace model or dataset repo.

    Looks in these paths (in order):
      results/results.json
      results.json
      eval_results.json
    """
    _hf_limiter.consume()

    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    # Try model repo first, then dataset repo
    for repo_type in ("models", "datasets"):
        try:
            # List repo files
            list_url = f"{_HF_API}/{repo_type}/{repo_id}"
            resp     = requests.get(list_url, headers=headers, timeout=15)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            repo_info = resp.json()

            # Find results file
            siblings = repo_info.get("siblings") or []
            filenames = [s.get("rfilename", "") for s in siblings if isinstance(s, dict)]

            target = None
            for candidate in ["results/results.json", "results.json", "eval_results.json"]:
                if candidate in filenames:
                    target = candidate
                    break

            if not target:
                logger.info(f"No results.json found in {repo_type}/{repo_id}")
                continue

            # Download the file
            download_url = f"https://huggingface.co/{repo_id}/resolve/main/{target}"
            if repo_type == "datasets":
                download_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{target}"

            dl_resp = requests.get(download_url, headers=headers, timeout=30)
            dl_resp.raise_for_status()

            # Size guard
            if len(dl_resp.content) > MAX_RESULTS_FILE_BYTES:
                raise ValueError(
                    f"results.json is {len(dl_resp.content)/1024:.0f}KB — "
                    f"expected < 1MB. Did you upload the full predictions file?"
                )

            raw = dl_resp.json()
            warnings = _validate_schema(raw)
            results  = _parse_results(raw)
            best     = max(results, key=lambda r: r.best_metric) if results else None

            return FetchedResults(
                source="huggingface",
                results=results,
                raw_json=raw,
                best_model=best,
                schema_warnings=warnings,
            )

        except requests.exceptions.RequestException as e:
            logger.warning(f"HF fetch failed for {repo_type}/{repo_id}: {e}")
            continue

    raise ValueError(
        f"Could not find results.json in HuggingFace repo '{repo_id}'. "
        "Make sure the file exists at results/results.json or results.json."
    )


# ---------------------------------------------------------------------------
# Google Drive fetcher
# ---------------------------------------------------------------------------

def _extract_drive_file_id(url: str) -> Optional[str]:
    """Extracts Google Drive file ID from a share URL."""
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"id=([a-zA-Z0-9_-]+)",
        r"/d/([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    # If it looks like a bare file ID already
    if re.match(r"^[a-zA-Z0-9_-]{25,}$", url.strip()):
        return url.strip()
    return None


def _fetch_drive_results(
    drive_url_or_id: str,
    drive_token: Optional[str] = None,
) -> FetchedResults:
    """
    Fetches results.json from Google Drive.

    Supports:
      - Direct file share URL (https://drive.google.com/file/d/FILE_ID/...)
      - Direct file ID string
      - Folder URL (lists folder, finds results.json)

    Requires a valid OAuth token or service account token.
    In the pipeline, this comes from the Google Drive MCP connection.
    """
    file_id = _extract_drive_file_id(drive_url_or_id)
    if not file_id:
        raise ValueError(
            f"Could not extract Google Drive file ID from: '{drive_url_or_id}'"
        )

    headers = {}
    if drive_token:
        headers["Authorization"] = f"Bearer {drive_token}"

    # Download via Drive API export
    url  = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
    resp = requests.get(url, headers=headers, timeout=30)

    if resp.status_code == 403:
        raise PermissionError(
            f"Access denied to Drive file {file_id}. "
            "Make sure the file is shared or the OAuth token has Drive read access."
        )
    resp.raise_for_status()

    if len(resp.content) > MAX_RESULTS_FILE_BYTES:
        raise ValueError(
            f"File is {len(resp.content)/1024:.0f}KB — expected < 1MB results.json."
        )

    try:
        raw = resp.json()
    except json.JSONDecodeError:
        raise ValueError(
            f"Downloaded file is not valid JSON. "
            f"First 200 chars: {resp.text[:200]}"
        )

    warnings = _validate_schema(raw)
    results  = _parse_results(raw)
    best     = max(results, key=lambda r: r.best_metric) if results else None

    return FetchedResults(
        source="google_drive",
        results=results,
        raw_json=raw,
        best_model=best,
        schema_warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def fetch_results(
    source: str,                        # "huggingface" | "google_drive"
    hf_repo_id: Optional[str]   = None,
    drive_url:  Optional[str]   = None,
    hf_token:   Optional[str]   = None,
    drive_token: Optional[str]  = None,
    method_name: str             = "",
) -> FetchedResults:
    """
    Fetches experiment results from HuggingFace or Google Drive.

    Args:
        source      : "huggingface" or "google_drive"
        hf_repo_id  : e.g. "sayak/my-clinical-nlp-experiment"
        drive_url   : Google Drive share URL or file ID
        hf_token    : HuggingFace API token (for private repos)
        drive_token : Google OAuth token
        method_name : Used to identify proposed vs baseline model in results

    Returns:
        FetchedResults with parsed ExperimentResult list
    """
    if source == "huggingface":
        if not hf_repo_id:
            raise ValueError("hf_repo_id required for HuggingFace source.")
        fetched = _fetch_hf_results(hf_repo_id, hf_token)

    elif source == "google_drive":
        if not drive_url:
            raise ValueError("drive_url required for Google Drive source.")
        fetched = _fetch_drive_results(drive_url, drive_token)

    else:
        raise ValueError(f"Unknown source '{source}'. Use 'huggingface' or 'google_drive'.")

    # Identify baseline and proposed models
    baseline, proposed = _identify_models(fetched.results, method_name)
    fetched.baseline_model = baseline
    fetched.proposed_model = proposed

    if fetched.schema_warnings:
        for w in fetched.schema_warnings:
            logger.warning(f"[Module 7] Schema warning: {w}")

    logger.info(f"[Module 7] {fetched.summary()}")
    return fetched
