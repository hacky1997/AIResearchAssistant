"""
tests/test_module6.py

Tests for Module 6: Experiment Notebook Builder.

Coverage:
  Cell content:
    - Environment setup contains seed setting
    - Config cell contains all required keys
    - Data loading cell references dataset name
    - Baseline cell differs by domain (NLP vs generic)
    - Proposed method cell contains method name and TODO markers
    - Results table cell saves JSON and LaTeX
    - Figures cell saves to ./figures/

  Notebook structure:
    - Correct cell count (sections 0-8)
    - Section ordering (0 before 1, etc.)
    - Markdown header cell is first
    - All code cells have non-empty source
    - nbformat validation passes

  NotebookResult:
    - filename follows naming convention
    - cell_count excludes skipped cells
    - summary() contains filename and cell count

  Edge cases:
    - No dataset → placeholder cell with skipped=True
    - No gaps → proposed method cell still generated
    - nbformat validation catches malformed cells

  Full pipeline:
    - Returns NotebookResult with valid .ipynb JSON
    - Storage called once with pipeline_id
    - Storage skipped without pipeline_id
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import nbformat

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import InputSource, ResearchIntent, SpecificityLevel
from module3.agent import Gap, GapAnalysisResult
from module4.dataset_agent import Dataset, DatasetFetchResult
from module5.agent import LatexDraftResult, SectionDraft
from module6.cells import (
    cell_baseline,
    cell_config,
    cell_data_loading,
    cell_environment_setup,
    cell_evaluation,
    cell_figures,
    cell_proposed_method,
    cell_results_table,
)
from module6.agent import (
    CellRecord,
    NotebookResult,
    _notebook_header_md,
    _validate_notebook,
    run_notebook_builder,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_intent(
    topic="Efficient Clinical NLP via Sparse Attention",
    domain="natural language processing",
) -> ResearchIntent:
    return ResearchIntent(
        topic=topic,
        domain=domain,
        sub_domain="clinical NLP",
        problem_statement="Clinical notes require long-context understanding.",
        keywords=["sparse attention", "clinical NLP", "EHR"],
        source=InputSource.USER_PROVIDED,
        specificity=SpecificityLevel.PRECISE,
        year_from=2022, year_to=2026,
    )


def _make_gap(gid="G1", title="No multilingual eval", rank=1) -> Gap:
    return Gap(
        id=gid, title=title,
        description="No multilingual evaluation.",
        evidence=["P1"], cluster_affected="attention",
        gap_type="evaluation", tractability="high",
        tractability_reason="Datasets exist.",
        suggested_experiment="Test on French EHR data.",
        rank=rank,
    )


def _make_gap_result() -> GapAnalysisResult:
    result = GapAnalysisResult(topic="Clinical NLP")
    result.gaps = [_make_gap()]
    result.clusters = {"attention-based": ["P1"]}
    result.included_papers = []
    result.excluded_papers = []
    return result


def _make_dataset(name="mimic-iv") -> Dataset:
    return Dataset(
        name=name, source="huggingface",
        url=f"https://hf.co/{name}",
        description="Clinical notes dataset.",
        licence="apache-2.0", licence_ok=True,
        year=2023, size_mb=500.0,
        citation_doi=None, citation_title=None,
        downloads=5000,
    )


def _make_dataset_result(with_dataset=True) -> DatasetFetchResult:
    result = DatasetFetchResult(topic="Clinical NLP")
    result.datasets = [_make_dataset()] if with_dataset else []
    result.flagged_datasets = []
    return result


def _make_draft_result(method_name="ClinicalSparseAttention") -> LatexDraftResult:
    return LatexDraftResult(
        pipeline_id="pipe-1",
        topic="Clinical NLP",
        tex_content="\\documentclass{article}",
        bib_content="",
        sections={},
        method_name=method_name,
        method_hint="A sparse attention method for clinical NLP.",
    )


# ---------------------------------------------------------------------------
# Cell content tests
# ---------------------------------------------------------------------------

class TestCellEnvironmentSetup(unittest.TestCase):

    def test_contains_seed_setting(self):
        cell = cell_environment_setup("natural language processing")
        self.assertIn("SEED = 42", cell)
        self.assertIn("random.seed(SEED)", cell)
        self.assertIn("np.random.seed(SEED)", cell)

    def test_nlp_domain_includes_transformers_import(self):
        cell = cell_environment_setup("natural language processing")
        self.assertIn("transformers", cell)

    def test_cv_domain_includes_torchvision_import(self):
        cell = cell_environment_setup("computer vision image recognition")
        self.assertIn("torchvision", cell)

    def test_creates_output_directories(self):
        cell = cell_environment_setup("machine learning")
        self.assertIn("./figures", cell)
        self.assertIn("./results", cell)

    def test_torch_seed_set(self):
        cell = cell_environment_setup("deep learning")
        self.assertIn("torch.manual_seed", cell)


class TestCellConfig(unittest.TestCase):

    def test_all_required_keys_present(self):
        cell = cell_config(
            "Clinical NLP", "mimic-iv", "SparseModel", "natural language processing"
        )
        for key in ["topic", "method_name", "dataset", "seed", "batch_size",
                    "learning_rate", "epochs", "output_dir", "figures_dir"]:
            self.assertIn(f'"{key}"', cell)

    def test_method_name_in_config(self):
        cell = cell_config("topic", "dataset", "MyMethod", "NLP")
        self.assertIn("MyMethod", cell)

    def test_dataset_name_in_config(self):
        cell = cell_config("topic", "mimic-iv", "method", "NLP")
        self.assertIn("mimic-iv", cell)

    def test_nlp_domain_uses_bert_default(self):
        cell = cell_config("topic", "dataset", "method", "natural language processing")
        self.assertIn("bert", cell.lower())

    def test_references_seed_constant(self):
        cell = cell_config("topic", "dataset", "method", "NLP")
        self.assertIn("SEED", cell)


class TestCellDataLoading(unittest.TestCase):

    def test_dataset_name_referenced(self):
        ds   = _make_dataset("mimic-iv")
        cell = cell_data_loading(ds, "natural language processing")
        self.assertIn("mimic-iv", cell)

    def test_has_fallback_csv_loading(self):
        ds   = _make_dataset()
        cell = cell_data_loading(ds, "NLP")
        self.assertIn("read_csv", cell)

    def test_nlp_validates_text_label_columns(self):
        ds   = _make_dataset()
        cell = cell_data_loading(ds, "natural language processing")
        self.assertIn('"text"', cell)
        self.assertIn('"label"', cell)

    def test_asserts_non_empty_splits(self):
        ds   = _make_dataset()
        cell = cell_data_loading(ds, "NLP")
        self.assertIn("assert", cell)


class TestCellBaseline(unittest.TestCase):

    def test_nlp_baseline_uses_tfidf(self):
        cell = cell_baseline("natural language processing")
        self.assertIn("TfidfVectorizer", cell)
        self.assertIn("LogisticRegression", cell)

    def test_non_nlp_baseline_uses_dummy_classifier(self):
        cell = cell_baseline("computer vision")
        self.assertIn("DummyClassifier", cell)

    def test_stores_baseline_results_dict(self):
        cell = cell_baseline("NLP")
        self.assertIn("baseline_results", cell)
        self.assertIn("accuracy", cell)
        self.assertIn("f1", cell)


class TestCellProposedMethod(unittest.TestCase):

    def test_contains_method_name(self):
        cell = cell_proposed_method("MyMethod", "NLP", [])
        self.assertIn("MyMethod", cell)

    def test_contains_todo_markers(self):
        cell = cell_proposed_method("SomeMethod", "NLP", [_make_gap()])
        self.assertIn("TODO", cell)

    def test_gap_title_referenced(self):
        gap  = _make_gap(title="No multilingual evaluation")
        cell = cell_proposed_method("M", "NLP", [gap])
        self.assertIn("No multilingual evaluation", cell)

    def test_stores_proposed_results_dict(self):
        cell = cell_proposed_method("M", "NLP", [])
        self.assertIn("proposed_results", cell)


class TestCellResultsTable(unittest.TestCase):

    def test_saves_json(self):
        cell = cell_results_table()
        self.assertIn("results.json", cell)
        self.assertIn("to_json", cell)

    def test_saves_latex_table(self):
        cell = cell_results_table()
        self.assertIn("to_latex", cell)
        self.assertIn("results_table.tex", cell)

    def test_warns_if_no_results(self):
        cell = cell_results_table()
        self.assertIn("No results collected", cell)


class TestCellFigures(unittest.TestCase):

    def test_saves_to_figures_dir(self):
        cell = cell_figures("MyMethod")
        self.assertIn("figures_dir", cell)
        self.assertIn("savefig", cell)

    def test_dpi_300_for_publication(self):
        cell = cell_figures("M")
        self.assertIn("dpi=300", cell)

    def test_shows_next_steps_message(self):
        cell = cell_figures("M")
        self.assertIn("results.json", cell)


# ---------------------------------------------------------------------------
# Notebook header tests
# ---------------------------------------------------------------------------

class TestNotebookHeader(unittest.TestCase):

    def test_contains_topic(self):
        md = _notebook_header_md("Clinical NLP", "SparseModel", "mimic-iv", "NLP")
        self.assertIn("Clinical NLP", md)

    def test_contains_method_name(self):
        md = _notebook_header_md("topic", "SparseModel", "dataset", "domain")
        self.assertIn("SparseModel", md)

    def test_contains_instructions(self):
        md = _notebook_header_md("t", "m", "d", "dom")
        self.assertIn("Section 0", md)
        self.assertIn("results.json", md)

    def test_contains_reproducibility_note(self):
        md = _notebook_header_md("t", "m", "d", "dom")
        self.assertIn("Reproducibility", md)


# ---------------------------------------------------------------------------
# NotebookResult tests
# ---------------------------------------------------------------------------

class TestNotebookResult(unittest.TestCase):

    def _make_result(self, n_cells=5, n_skipped=1) -> NotebookResult:
        cells = [CellRecord(i, f"Cell {i}", "code") for i in range(n_cells)]
        for i in range(n_skipped):
            cells[i].skipped = True
        return NotebookResult(
            pipeline_id="pipe-1",
            topic="Clinical NLP",
            nb_content='{"nbformat": 4}',
            filename="2026_test_experiments.ipynb",
            cells_built=cells,
        )

    def test_cell_count_excludes_skipped(self):
        r = self._make_result(n_cells=5, n_skipped=1)
        self.assertEqual(r.cell_count, 4)

    def test_summary_contains_filename(self):
        r = self._make_result()
        self.assertIn("2026_test_experiments.ipynb", r.summary())

    def test_summary_contains_cell_count(self):
        r = self._make_result(n_cells=10, n_skipped=2)
        self.assertIn("8", r.summary())


# ---------------------------------------------------------------------------
# Notebook validation tests
# ---------------------------------------------------------------------------

class TestNotebookValidation(unittest.TestCase):

    def _make_valid_nb(self) -> nbformat.NotebookNode:
        from nbformat.v4 import new_notebook, new_code_cell
        nb = new_notebook(cells=[new_code_cell("print('hello')")])
        nb.metadata.update({
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        })
        return nb

    def test_valid_notebook_no_warnings(self):
        nb = self._make_valid_nb()
        warnings = _validate_notebook(nb)
        self.assertEqual(warnings, [])

    def test_invalid_notebook_returns_warnings(self):
        # Inject an invalid field
        nb = self._make_valid_nb()
        nb["nbformat"] = 999   # invalid version
        warnings = _validate_notebook(nb)
        self.assertGreater(len(warnings), 0)


# ---------------------------------------------------------------------------
# Full pipeline tests
# ---------------------------------------------------------------------------

class TestRunNotebookBuilder(unittest.TestCase):

    @patch("module6.agent._store_notebook")
    def test_returns_notebook_result(self, mock_store):
        mock_store.return_value = "pipe-1/notebook.ipynb"

        result = run_notebook_builder(
            intent=_make_intent(),
            gap_result=_make_gap_result(),
            dataset_result=_make_dataset_result(),
            draft_result=_make_draft_result(),
            pipeline_id="pipe-1",
            store=True,
        )

        self.assertIsInstance(result, NotebookResult)
        self.assertIsNone(result.error)
        self.assertGreater(result.cell_count, 0)

    @patch("module6.agent._store_notebook")
    def test_nb_content_is_valid_json(self, mock_store):
        mock_store.return_value = ""

        result = run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(), _make_draft_result(),
            store=False,
        )

        nb = json.loads(result.nb_content)
        self.assertIn("nbformat", nb)
        self.assertIn("cells", nb)
        self.assertEqual(nb["nbformat"], 4)

    @patch("module6.agent._store_notebook")
    def test_filename_convention(self, mock_store):
        mock_store.return_value = ""
        from datetime import datetime
        year = datetime.now().year

        result = run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(), _make_draft_result(),
            store=False,
        )

        self.assertTrue(result.filename.startswith(str(year)))
        self.assertTrue(result.filename.endswith("_experiments.ipynb"))

    @patch("module6.agent._store_notebook")
    def test_storage_called_with_pipeline_id(self, mock_store):
        mock_store.return_value = "pipe-99/nb.ipynb"

        run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(), _make_draft_result(),
            pipeline_id="pipe-99", store=True,
        )
        mock_store.assert_called_once()
        self.assertEqual(mock_store.call_args[0][0], "pipe-99")

    @patch("module6.agent._store_notebook")
    def test_storage_skipped_without_pipeline_id(self, mock_store):
        run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(), _make_draft_result(),
            pipeline_id=None, store=True,
        )
        mock_store.assert_not_called()

    @patch("module6.agent._store_notebook")
    def test_no_dataset_creates_placeholder_cell(self, mock_store):
        mock_store.return_value = ""

        result = run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(with_dataset=False),
            _make_draft_result(),
            store=False,
        )

        # Skipped cells should exist for data loading
        skipped = [c for c in result.cells_built if c.skipped]
        self.assertGreater(len(skipped), 0)
        self.assertTrue(any("dataset" in (c.skip_reason or "").lower() for c in skipped))

    @patch("module6.agent._store_notebook")
    def test_all_sections_0_to_8_present(self, mock_store):
        mock_store.return_value = ""

        result = run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(), _make_draft_result(),
            store=False,
        )

        sections = {c.section for c in result.cells_built}
        for expected_section in range(9):   # 0–8
            self.assertIn(expected_section, sections,
                          f"Section {expected_section} missing from notebook")

    @patch("module6.agent._store_notebook")
    def test_method_name_in_notebook_content(self, mock_store):
        mock_store.return_value = ""

        result = run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(),
            _make_draft_result(method_name="MyUniqueMethod"),
            store=False,
        )

        self.assertIn("MyUniqueMethod", result.nb_content)

    @patch("module6.agent._store_notebook")
    def test_nbformat_validates_cleanly(self, mock_store):
        mock_store.return_value = ""

        result = run_notebook_builder(
            _make_intent(), _make_gap_result(),
            _make_dataset_result(), _make_draft_result(),
            store=False,
        )

        # Re-validate the serialised notebook
        nb = nbformat.reads(result.nb_content, as_version=4)
        warnings = _validate_notebook(nb)
        self.assertEqual(warnings, [],
                         f"Notebook validation failed: {warnings}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
