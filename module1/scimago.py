"""
module1/scimago.py

Scimago Q1 Journal Rank Validator.

The Scimago Journal & Country Rank publishes annual CSV exports of all
indexed journals with their SJR score and quartile classification.

HOW TO GET THE DATA (run once, then commit the CSV):
  curl -L "https://www.scimagojr.com/journalrank.php?out=xls" \
       -o module1/data/scimago.csv

The CSV columns we care about:
  - Title          : Journal name
  - Issn           : ISSN(s), semicolon-separated, may have spaces
  - SJR            : SJR score (float)
  - SJR Best Quartile : Q1 / Q2 / Q3 / Q4

Design:
  - CSV is loaded once at import time into a pandas DataFrame
  - ISSN lookup is O(1) via a pre-built dict
  - Title fuzzy lookup is a fallback when ISSN is unavailable
  - All lookups are read-only — no network calls at query time
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_MODULE_DIR  = Path(__file__).parent
_DATA_DIR    = _MODULE_DIR / "data"
_CSV_PATH    = _DATA_DIR / "scimago.csv"
_SAMPLE_PATH = _DATA_DIR / "scimago_sample.csv"   # used in tests / CI


# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

def _normalise_issn(raw: str) -> list[str]:
    """
    Scimago stores ISSNs like '1234-5678; 8765-4321'.
    Returns a list of normalised ISSNs (no dashes, uppercase).
    """
    return [re.sub(r"[^0-9X]", "", part.upper()) for part in raw.split(";") if part.strip()]


@lru_cache(maxsize=1)
def _load_db() -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """
    Loads the Scimago CSV and builds two lookup indices:
      issn_index : normalised ISSN → quartile string ("Q1", "Q2", ...)
      title_index: lowercased title → quartile string

    Returns (df, issn_index, title_index).
    Cached — only runs once per process.
    """
    path = _CSV_PATH if _CSV_PATH.exists() else _SAMPLE_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Scimago CSV not found at {_CSV_PATH}.\n"
            "Download it with:\n"
            "  curl -L 'https://www.scimagojr.com/journalrank.php?out=xls' "
            "-o module1/data/scimago.csv"
        )

    # Scimago uses semicolon as the CSV separator
    df = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    # Normalise the quartile column — sometimes it has leading spaces
    quartile_col = "SJR Best Quartile"
    if quartile_col not in df.columns:
        raise ValueError(
            f"Expected column '{quartile_col}' not found. "
            f"Columns present: {list(df.columns)}"
        )
    df[quartile_col] = df[quartile_col].str.strip()

    # Build ISSN → quartile index
    issn_index: dict[str, str] = {}
    for _, row in df.iterrows():
        raw_issn = str(row.get("Issn", "") or "")
        quartile  = str(row.get(quartile_col, "") or "").strip()
        if not quartile or quartile == "nan":
            continue
        for issn in _normalise_issn(raw_issn):
            if issn:
                issn_index[issn] = quartile

    # Build title → quartile index (lowercase for case-insensitive lookup)
    title_index: dict[str, str] = {}
    for _, row in df.iterrows():
        title    = str(row.get("Title", "") or "").strip().lower()
        quartile = str(row.get(quartile_col, "") or "").strip()
        if title and quartile and quartile != "nan":
            title_index[title] = quartile

    return df, issn_index, title_index


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ValidationResult:
    __slots__ = ("is_q1", "quartile", "method", "matched_on")

    def __init__(
        self,
        is_q1: bool,
        quartile: Optional[str],
        method: str,           # "issn" | "title" | "not_found"
        matched_on: str,       # the value that matched
    ):
        self.is_q1      = is_q1
        self.quartile   = quartile
        self.method     = method
        self.matched_on = matched_on

    def __repr__(self) -> str:
        return (
            f"ValidationResult(is_q1={self.is_q1}, quartile={self.quartile!r}, "
            f"method={self.method!r})"
        )


def validate_journal(
    issn: Optional[str] = None,
    title: Optional[str] = None,
) -> ValidationResult:
    """
    Check whether a journal is Q1 in Scimago.

    Lookup order:
      1. ISSN (exact, after normalisation) — most reliable
      2. Title (exact lowercase match) — fallback when ISSN unavailable
      3. not_found — return is_q1=False, quartile=None

    Args:
        issn  : ISSN string (e.g. "1234-5678" or "12345678")
        title : Journal title (case-insensitive)

    Returns:
        ValidationResult
    """
    _, issn_index, title_index = _load_db()

    # Path 1: ISSN lookup
    if issn:
        normalised = _normalise_issn(issn)
        for n in normalised:
            if n in issn_index:
                q = issn_index[n]
                return ValidationResult(
                    is_q1=q == "Q1",
                    quartile=q,
                    method="issn",
                    matched_on=n,
                )

    # Path 2: Title lookup
    if title:
        key = title.strip().lower()
        if key in title_index:
            q = title_index[key]
            return ValidationResult(
                is_q1=q == "Q1",
                quartile=q,
                method="title",
                matched_on=title,
            )

    # Path 3: Not found
    return ValidationResult(
        is_q1=False,
        quartile=None,
        method="not_found",
        matched_on=issn or title or "unknown",
    )


def is_q1(issn: Optional[str] = None, title: Optional[str] = None) -> bool:
    """Convenience wrapper — returns True only if journal is confirmed Q1."""
    return validate_journal(issn=issn, title=title).is_q1


def get_sjr_score(issn: Optional[str] = None, title: Optional[str] = None) -> Optional[float]:
    """Returns the SJR score for a journal, or None if not found."""
    df, issn_index, _ = _load_db()

    if issn:
        normalised = _normalise_issn(issn)
        for n in normalised:
            mask = df["Issn"].apply(
                lambda x: any(n == i for i in _normalise_issn(str(x or "")))
            )
            rows = df[mask]
            if not rows.empty:
                try:
                    return float(str(rows.iloc[0]["SJR"]).replace(",", "."))
                except (ValueError, KeyError):
                    return None

    if title:
        mask = df["Title"].str.lower() == title.strip().lower()
        rows = df[mask]
        if not rows.empty:
            try:
                return float(str(rows.iloc[0]["SJR"]).replace(",", "."))
            except (ValueError, KeyError):
                return None

    return None
