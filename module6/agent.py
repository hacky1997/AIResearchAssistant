"""
module6/agent.py

Experiment Notebook Builder — Module 6.

Input:
  - ResearchIntent (Module 0)
  - GapAnalysisResult (Module 3)
  - DatasetFetchResult (Module 4)
  - LatexDraftResult (Module 5) — for method_name and method_hint

Output:
  - NotebookResult containing:
    - .ipynb file content (nbformat v4)
    - Validation report
    - Storage path in Supabase

Design decisions:
  - Notebooks are built programmatically using nbformat — not by an LLM.
    LLM-generated code cells are unreliable: they hallucinate library APIs,
    break on import, and produce cells that don't run in sequence.
    The cells.py templates are tested Python — they run on first attempt.

  - Every cell is marked with its section number in the first comment.
    This makes the notebook readable when opened and makes debugging easy
    (error in cell tells you exactly which section failed).

  - The config cell is always Section 1. All other cells read CONFIG.
    This means the notebook has exactly one place to change hyperparameters.

  - TODO markers are explicit. Sections that require user implementation
    (the proposed method skeleton) are clearly marked % TODO so the
    researcher knows exactly what to fill in.

  - nbformat validation runs before storage. A notebook that can't be
    opened by Jupyter is worse than no notebook at all.

  - Compatible with Google Colab and Kaggle out of the box.
    No local Jupyter installation required.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from core.models import ResearchIntent
from module3.agent import GapAnalysisResult
from module4.dataset_agent import DatasetFetchResult, Dataset
from module5.agent import LatexDraftResult
from module6.cells import (
    cell_baseline,
    cell_config,
    cell_data_loading,
    cell_eda,
    cell_environment_setup,
    cell_evaluation,
    cell_figures,
    cell_proposed_method,
    cell_results_table,
)

logger = logging.getLogger(__name__)

CURRENT_YEAR = datetime.now(timezone.utc).year


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------

@dataclass
class CellRecord:
    section:  int
    title:    str
    type:     str          # "code" | "markdown"
    skipped:  bool = False
    skip_reason: Optional[str] = None


@dataclass
class NotebookResult:
    pipeline_id:   Optional[str]
    topic:         str
    nb_content:    str             # JSON string of the .ipynb
    filename:      str
    storage_path:  Optional[str]  = None
    cells_built:   list[CellRecord] = field(default_factory=list)
    warnings:      list[str]       = field(default_factory=list)
    error:         Optional[str]   = None

    @property
    def cell_count(self) -> int:
        return len([c for c in self.cells_built if not c.skipped])

    def summary(self) -> str:
        return (
            f"Notebook: {self.filename} | "
            f"{self.cell_count} cells | "
            f"{len(self.warnings)} warnings"
        )


# ---------------------------------------------------------------------------
# Notebook metadata helpers
# ---------------------------------------------------------------------------

def _notebook_header_md(
    topic: str,
    method_name: str,
    dataset_name: str,
    domain: str,
) -> str:
    """Top-level markdown cell — describes the notebook purpose."""
    return f"""# Experiment Notebook — {topic}

**Method:** {method_name}
**Dataset:** {dataset_name}
**Domain:** {domain}
**Generated:** {CURRENT_YEAR}

---

## Instructions

1. Run **Section 0** first (environment setup + seeds)
2. Edit **Section 1** (CONFIG) if you need different hyperparameters
3. Run **Section 2** to load data — replace `{dataset_name}` with your dataset if needed
4. **Section 4** runs the baseline — do not skip this
5. **Section 5** is your proposed method skeleton — fill in the TODO blocks
6. After running all experiments, **Section 7** saves `results.json`
7. Share `results.json` via HuggingFace Hub or Google Drive for the final paper

> **Reproducibility note:** All random seeds are fixed in Section 0.
> Results should be reproducible across runs on the same hardware.

---"""


def _section_header_md(section_num: int, title: str, description: str = "") -> str:
    """Markdown cell used as a visual separator between sections."""
    desc_line = f"\n_{description}_" if description else ""
    return f"---\n## Section {section_num}: {title}{desc_line}"


# ---------------------------------------------------------------------------
# nbformat cell builders
# ---------------------------------------------------------------------------

def _code_cell(source: str, section: int, title: str) -> tuple[nbformat.NotebookNode, CellRecord]:
    cell   = new_code_cell(source=source)
    record = CellRecord(section=section, title=title, type="code")
    return cell, record


def _md_cell(source: str, section: int, title: str) -> tuple[nbformat.NotebookNode, CellRecord]:
    cell   = new_markdown_cell(source=source)
    record = CellRecord(section=section, title=title, type="markdown")
    return cell, record


# ---------------------------------------------------------------------------
# Notebook validator
# ---------------------------------------------------------------------------

def _validate_notebook(nb: nbformat.NotebookNode) -> list[str]:
    """
    Validates the notebook using nbformat's built-in validator.
    Returns list of warning strings. Empty = valid.
    """
    warnings_out: list[str] = []
    try:
        nbformat.validate(nb, version=4)
    except nbformat.ValidationError as e:
        warnings_out.append(f"nbformat validation error: {e.message}")
    except Exception as e:
        warnings_out.append(f"Notebook validation failed: {e}")
    return warnings_out


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store_notebook(pipeline_id: str, result: NotebookResult) -> str:
    """Stores .ipynb to Supabase Storage. Returns storage path."""
    try:
        from supabase import create_client
        db = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_KEY"],
        )
        path = f"{pipeline_id}/{result.filename}"
        db.storage.from_("pipeline-outputs").upload(
            path=path,
            file=result.nb_content.encode("utf-8"),
            file_options={"content-type": "application/x-ipynb+json"},
        )
        logger.info(f"[Module 6] Notebook stored: {path}")
        return path
    except Exception as e:
        logger.error(f"[Module 6] Storage failed: {e}")
        return ""


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------

def run_notebook_builder(
    intent: ResearchIntent,
    gap_result: GapAnalysisResult,
    dataset_result: DatasetFetchResult,
    draft_result: LatexDraftResult,
    pipeline_id: Optional[str] = None,
    store: bool = True,
) -> NotebookResult:
    """
    Main entry point for Module 6.

    Args:
        intent         : ResearchIntent (Module 0)
        gap_result     : GapAnalysisResult (Module 3)
        dataset_result : DatasetFetchResult (Module 4)
        draft_result   : LatexDraftResult (Module 5) — for method_name
        pipeline_id    : For storage
        store          : Whether to persist to Supabase

    Returns:
        NotebookResult
    """
    topic       = intent.topic
    domain      = intent.domain or topic
    method_name = draft_result.method_name or "ProposedMethod"
    gaps        = gap_result.gaps if gap_result else []

    # Pick best dataset (first permissive, else first flagged, else placeholder)
    dataset: Optional[Dataset] = None
    if dataset_result.permissive_datasets:
        dataset = dataset_result.permissive_datasets[0]
    elif dataset_result.flagged_datasets:
        dataset = dataset_result.flagged_datasets[0]

    dataset_name = dataset.name if dataset else "your-dataset"

    result = NotebookResult(
        pipeline_id=pipeline_id,
        topic=topic,
        nb_content="",
        filename="",
    )

    logger.info(
        f"[Module 6] Building notebook | topic='{topic}' | "
        f"method='{method_name}' | dataset='{dataset_name}'"
    )

    # ── Build notebook ───────────────────────────────────────────────────────
    cells_nb:      list[nbformat.NotebookNode] = []
    cells_records: list[CellRecord]            = []

    def add(cell, record):
        cells_nb.append(cell)
        cells_records.append(record)

    # Header markdown
    c, r = _md_cell(
        _notebook_header_md(topic, method_name, dataset_name, domain),
        section=0, title="Header",
    )
    add(c, r)

    # Section 0 — Environment setup
    c, r = _md_cell(
        _section_header_md(0, "Environment Setup", "Run this first. Sets seeds and checks GPU."),
        section=0, title="Section 0 header",
    )
    add(c, r)
    c, r = _code_cell(cell_environment_setup(domain), section=0, title="Environment setup")
    add(c, r)

    # Section 1 — Config
    c, r = _md_cell(
        _section_header_md(1, "Configuration", "Edit hyperparameters here only."),
        section=1, title="Section 1 header",
    )
    add(c, r)
    c, r = _code_cell(
        cell_config(topic, dataset_name, method_name, domain),
        section=1, title="Config block",
    )
    add(c, r)

    # Section 2 — Data loading
    if dataset:
        c, r = _md_cell(
            _section_header_md(2, "Data Loading", f"Loads {dataset_name} from HuggingFace Hub."),
            section=2, title="Section 2 header",
        )
        add(c, r)
        c, r = _code_cell(cell_data_loading(dataset, domain), section=2, title="Data loading")
        add(c, r)
    else:
        c, r = _md_cell(
            "## Section 2: Data Loading\n\n"
            "> ⚠️ **No dataset found.** Replace the cell below with your data loading code.",
            section=2, title="Section 2 header (no dataset)",
        )
        add(c, r)
        placeholder = (
            "# TODO: Load your dataset here\n"
            "# df_train = pd.read_csv('./data/train.csv')\n"
            "# df_val   = pd.read_csv('./data/val.csv')\n"
            "# df_test  = pd.read_csv('./data/test.csv')\n"
            "raise NotImplementedError('Load your dataset above')"
        )
        c, r = _code_cell(placeholder, section=2, title="Data loading placeholder")
        r.skipped = True
        r.skip_reason = "No dataset found"
        add(c, r)

    # Section 3 — EDA
    c, r = _md_cell(
        _section_header_md(3, "Exploratory Data Analysis",
                           "Understand class distribution and data quality."),
        section=3, title="Section 3 header",
    )
    add(c, r)
    c, r = _code_cell(cell_eda(domain), section=3, title="EDA")
    add(c, r)

    # Section 4 — Baseline
    c, r = _md_cell(
        _section_header_md(4, "Baseline Experiment",
                           "Establishes the performance floor. Must run before proposed method."),
        section=4, title="Section 4 header",
    )
    add(c, r)
    c, r = _code_cell(cell_baseline(domain), section=4, title="Baseline experiment")
    add(c, r)

    # Section 5 — Proposed method
    c, r = _md_cell(
        _section_header_md(5, f"Proposed Method — {method_name}",
                           "Fill in the TODO blocks with your actual implementation."),
        section=5, title="Section 5 header",
    )
    add(c, r)
    c, r = _code_cell(
        cell_proposed_method(method_name, domain, gaps),
        section=5, title=f"Proposed method — {method_name}",
    )
    add(c, r)

    # Section 6 — Evaluation
    c, r = _md_cell(
        _section_header_md(6, "Evaluation", "Compute metrics and confusion matrices."),
        section=6, title="Section 6 header",
    )
    add(c, r)
    c, r = _code_cell(cell_evaluation(domain), section=6, title="Evaluation")
    add(c, r)

    # Section 7 — Results table
    c, r = _md_cell(
        _section_header_md(7, "Results Table",
                           "Saves results.json and LaTeX table. Share results.json for final paper."),
        section=7, title="Section 7 header",
    )
    add(c, r)
    c, r = _code_cell(cell_results_table(), section=7, title="Results table")
    add(c, r)

    # Section 8 — Figures
    c, r = _md_cell(
        _section_header_md(8, "Figures", "Publication-ready plots saved to ./figures/"),
        section=8, title="Section 8 header",
    )
    add(c, r)
    c, r = _code_cell(cell_figures(method_name), section=8, title="Figures")
    add(c, r)

    # ── Assemble notebook ────────────────────────────────────────────────────
    nb = new_notebook(cells=cells_nb)
    nb.metadata.update({
        "kernelspec": {
            "display_name": "Python 3",
            "language":     "python",
            "name":         "python3",
        },
        "language_info": {
            "name":    "python",
            "version": "3.10.0",
        },
    })

    # ── Validate ─────────────────────────────────────────────────────────────
    nb_warnings = _validate_notebook(nb)
    result.warnings      = nb_warnings
    result.cells_built   = cells_records

    if nb_warnings:
        for w in nb_warnings:
            logger.warning(f"[Module 6] ⚠️ {w}")

    # ── Serialise ────────────────────────────────────────────────────────────
    result.nb_content = nbformat.writes(nb)

    # ── Filename ─────────────────────────────────────────────────────────────
    slug = re.sub(r"[^a-z0-9]", "_", topic.lower())[:30].strip("_")
    result.filename = f"{CURRENT_YEAR}_{slug}_experiments.ipynb"

    # ── Store ─────────────────────────────────────────────────────────────────
    if store and pipeline_id:
        path = _store_notebook(pipeline_id, result)
        result.storage_path = path

    logger.info(f"[Module 6] {result.summary()}")
    return result
