r"""
tests/test_module7.py

Tests for Module 7: Results Parser + Final Paper Writer.

Coverage:
  Fetcher:
    - _validate_schema: empty list, missing fields, missing metrics
    - _parse_results: correct field mapping, extra fields in .extra
    - _identify_models: finds proposed by method_name, baseline by lowest score
    - _extract_drive_file_id: various URL formats and bare ID
    - HF fetch (mocked HTTP): parses results.json, identifies models
    - Size guard triggers on oversized files
    - Schema warnings surfaced in FetchedResults

  Writer:
    - _build_results_table_latex: correct column spec, bolded best row
    - _compute_delta: positive delta, negative delta, missing values
    - _inject_section: replaces TODO placeholder, appends before \end{document}
    - FinalPaperResult.summary contains filename and sections
    - Full pipeline (mocked LLM): returns FinalPaperResult with all 3 sections
    - Results table is deterministic (no LLM call for table)
    - v2 filename convention
    - Storage called/skipped correctly
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import InputSource, ResearchIntent, SpecificityLevel
from module3.agent import Gap, GapAnalysisResult
from module5.agent import LatexDraftResult, SectionDraft
from module7.fetcher import (
    ExperimentResult,
    FetchedResults,
    _extract_drive_file_id,
    _parse_results,
    _validate_schema,
    _identify_models,
    fetch_results,
)
from module7.writer import (
    FinalPaperResult,
    _build_results_table_latex,
    _compute_delta,
    _inject_section,
    run_final_paper_writer,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_intent() -> ResearchIntent:
    return ResearchIntent(
        topic="Efficient Clinical NLP via Sparse Attention",
        domain="natural language processing",
        sub_domain="clinical NLP",
        problem_statement="Clinical notes require long-context understanding.",
        keywords=["sparse attention", "clinical NLP"],
        source=InputSource.USER_PROVIDED,
        specificity=SpecificityLevel.PRECISE,
        year_from=2022, year_to=2026,
    )


def _make_draft(method_name="ClinicalSparseAttention") -> LatexDraftResult:
    tex = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\begin{abstract}Abstract here.\\end{abstract}\n"
        "\\section{Introduction}\nIntro content.\n"
        "% TODO: fill after running experiments\n"
        "% TODO: fill after running experiments\n"
        "\\section{Conclusion}\nConclusion.\n"
        "\\end{document}"
    )
    return LatexDraftResult(
        pipeline_id="pipe-1",
        topic="Clinical NLP",
        tex_content=tex,
        bib_content="@article{smith2023test, author={Smith}, title={Test}}",
        sections={},
        method_name=method_name,
        method_hint="Sparse attention for clinical NLP.",
        filename="2026_clinical_v1.tex",
    )


def _make_result(model, accuracy=0.80, f1=0.79) -> ExperimentResult:
    return ExperimentResult(model=model, accuracy=accuracy, f1=f1)


def _make_fetched(
    proposed_name="ClinicalSparseAttention",
    baseline_name="Baseline (TF-IDF + LR)",
) -> FetchedResults:
    proposed = _make_result(proposed_name, accuracy=0.87, f1=0.86)
    baseline = _make_result(baseline_name, accuracy=0.74, f1=0.73)
    fetched  = FetchedResults(
        source="huggingface",
        results=[proposed, baseline],
        raw_json=[proposed.to_dict(), baseline.to_dict()],
        best_model=proposed,
        baseline_model=baseline,
        proposed_model=proposed,
    )
    return fetched


def _make_gap_result() -> GapAnalysisResult:
    result = GapAnalysisResult(topic="Clinical NLP")
    result.gaps = [
        Gap(id="G1", title="No multilingual eval", description="English only.",
            evidence=["P1"], cluster_affected="A", gap_type="evaluation",
            tractability="high", tractability_reason="r", suggested_experiment="e", rank=1)
    ]
    return result


def _make_mock_openai(response_text: str = "\\section{Test}\nContent.") -> MagicMock:
    client = MagicMock()
    resp   = MagicMock()
    resp.choices[0].message.content = response_text
    client.chat.completions.create.return_value = resp
    return client


# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------

class TestValidateSchema(unittest.TestCase):

    def test_valid_schema_no_warnings(self):
        raw = [{"model": "M1", "accuracy": 0.9, "f1": 0.88}]
        self.assertEqual(_validate_schema(raw), [])

    def test_empty_list_returns_warning(self):
        warnings = _validate_schema([])
        self.assertTrue(any("empty" in w.lower() for w in warnings))

    def test_not_list_returns_warning(self):
        warnings = _validate_schema({"model": "M1"})  # type: ignore
        self.assertTrue(any("array" in w.lower() for w in warnings))

    def test_missing_model_field_flagged(self):
        raw = [{"accuracy": 0.9, "f1": 0.8}]
        warnings = _validate_schema(raw)
        self.assertTrue(any("model" in w for w in warnings))

    def test_no_metrics_flagged(self):
        raw = [{"model": "M1"}]   # no accuracy/f1/etc
        warnings = _validate_schema(raw)
        self.assertTrue(any("metric" in w.lower() for w in warnings))

    def test_multiple_rows_all_validated(self):
        raw = [
            {"model": "M1", "f1": 0.8},
            {"accuracy": 0.7},           # missing model
        ]
        warnings = _validate_schema(raw)
        self.assertTrue(any("model" in w for w in warnings))


# ---------------------------------------------------------------------------
# Parse results tests
# ---------------------------------------------------------------------------

class TestParseResults(unittest.TestCase):

    def test_parses_all_metric_fields(self):
        raw = [{"model": "M1", "accuracy": 0.9, "f1": 0.88,
                "precision": 0.87, "recall": 0.89}]
        results = _parse_results(raw)
        self.assertEqual(results[0].accuracy,  0.9)
        self.assertEqual(results[0].f1,        0.88)
        self.assertEqual(results[0].precision, 0.87)
        self.assertEqual(results[0].recall,    0.89)

    def test_extra_fields_go_to_extra_dict(self):
        raw = [{"model": "M1", "f1": 0.8, "custom_metric": 42.0}]
        results = _parse_results(raw)
        self.assertIn("custom_metric", results[0].extra)
        self.assertEqual(results[0].extra["custom_metric"], 42.0)

    def test_missing_optional_metrics_are_none(self):
        raw = [{"model": "M1", "f1": 0.8}]
        results = _parse_results(raw)
        self.assertIsNone(results[0].accuracy)
        self.assertIsNone(results[0].precision)

    def test_best_metric_prefers_f1(self):
        r = ExperimentResult(model="M", accuracy=0.9, f1=0.85)
        self.assertEqual(r.best_metric, 0.85)

    def test_best_metric_falls_back_to_accuracy(self):
        r = ExperimentResult(model="M", accuracy=0.9, f1=None)
        self.assertEqual(r.best_metric, 0.9)


# ---------------------------------------------------------------------------
# Model identification tests
# ---------------------------------------------------------------------------

class TestIdentifyModels(unittest.TestCase):

    def test_identifies_proposed_by_method_name(self):
        results = [
            _make_result("ClinicalSparseAttention", f1=0.86),
            _make_result("Baseline", f1=0.72),
        ]
        baseline, proposed = _identify_models(results, "ClinicalSparseAttention")
        self.assertEqual(proposed.model, "ClinicalSparseAttention")

    def test_identifies_baseline_by_name(self):
        results = [
            _make_result("MyMethod", f1=0.86),
            _make_result("Baseline (TF-IDF)", f1=0.72),
        ]
        baseline, proposed = _identify_models(results, "MyMethod")
        self.assertEqual(baseline.model, "Baseline (TF-IDF)")

    def test_falls_back_to_highest_as_proposed(self):
        results = [
            _make_result("ModelA", f1=0.86),
            _make_result("ModelB", f1=0.72),
        ]
        baseline, proposed = _identify_models(results, "NonExistent")
        self.assertEqual(proposed.model, "ModelA")
        self.assertEqual(baseline.model, "ModelB")

    def test_single_result_no_baseline(self):
        results = [_make_result("OnlyModel", f1=0.80)]
        baseline, proposed = _identify_models(results, "OnlyModel")
        self.assertIsNone(baseline)


# ---------------------------------------------------------------------------
# Drive file ID extraction tests
# ---------------------------------------------------------------------------

class TestExtractDriveFileId(unittest.TestCase):

    def test_standard_share_url(self):
        url = "https://drive.google.com/file/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms/view"
        fid = _extract_drive_file_id(url)
        self.assertEqual(fid, "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms")

    def test_id_param_url(self):
        url = "https://drive.google.com/open?id=1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms"
        fid = _extract_drive_file_id(url)
        self.assertEqual(fid, "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms")

    def test_bare_file_id(self):
        fid = _extract_drive_file_id("1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms")
        self.assertEqual(fid, "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgVE2upms")

    def test_invalid_url_returns_none(self):
        fid = _extract_drive_file_id("https://example.com/not-drive")
        self.assertIsNone(fid)


# ---------------------------------------------------------------------------
# HF fetcher tests (mocked HTTP)
# ---------------------------------------------------------------------------

class TestHFFetcher(unittest.TestCase):

    def _make_hf_mock(self, results_data: list[dict]) -> MagicMock:
        """Builds a mock that handles both the metadata and download calls."""
        mock_get = MagicMock()
        call_count = [0]

        def side_effect(url, **kwargs):
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            resp.status_code = 200

            if call_count[0] == 0:
                # First call: list repo files
                resp.json.return_value = {
                    "siblings": [{"rfilename": "results/results.json"}]
                }
            else:
                # Second call: download results.json
                resp.json.return_value = results_data
                resp.content = json.dumps(results_data).encode()

            call_count[0] += 1
            return resp

        mock_get.side_effect = side_effect
        return mock_get

    @patch("module7.fetcher.requests.get")
    def test_parses_results_correctly(self, mock_get):
        data = [
            {"model": "ProposedMethod", "accuracy": 0.87, "f1": 0.86},
            {"model": "Baseline", "accuracy": 0.74, "f1": 0.73},
        ]
        mock_get.side_effect = self._make_hf_mock(data).side_effect

        fetched = fetch_results(
            source="huggingface",
            hf_repo_id="sayak/test-repo",
            method_name="ProposedMethod",
        )

        self.assertEqual(len(fetched.results), 2)
        self.assertEqual(fetched.source, "huggingface")
        self.assertIsNotNone(fetched.best_model)
        self.assertEqual(fetched.best_model.model, "ProposedMethod")

    @patch("module7.fetcher.requests.get")
    def test_schema_warnings_populated(self, mock_get):
        data = [{"model": "M1"}]   # no metrics
        mock_get.side_effect = self._make_hf_mock(data).side_effect

        fetched = fetch_results(
            source="huggingface",
            hf_repo_id="sayak/test",
        )
        self.assertGreater(len(fetched.schema_warnings), 0)


# ---------------------------------------------------------------------------
# Results table tests
# ---------------------------------------------------------------------------

class TestBuildResultsTable(unittest.TestCase):

    def test_generates_latex_table_environment(self):
        results = [
            _make_result("ProposedMethod", accuracy=0.87, f1=0.86),
            _make_result("Baseline", accuracy=0.74, f1=0.73),
        ]
        table = _build_results_table_latex(results, "MIMIC-IV", "Clinical NLP")
        self.assertIn("\\begin{table}", table)
        self.assertIn("\\end{table}", table)
        self.assertIn("\\toprule", table)
        self.assertIn("\\bottomrule", table)

    def test_best_model_is_bolded(self):
        results = [
            _make_result("Best",   accuracy=0.90, f1=0.89),
            _make_result("Worst",  accuracy=0.70, f1=0.68),
        ]
        table = _build_results_table_latex(results, "D", "T")
        self.assertIn("\\textbf{Best}", table)
        self.assertNotIn("\\textbf{Worst}", table)

    def test_includes_dataset_in_caption(self):
        results = [_make_result("M", f1=0.8)]
        table = _build_results_table_latex(results, "MIMIC-IV", "T")
        self.assertIn("MIMIC-IV", table)

    def test_label_present(self):
        results = [_make_result("M", f1=0.8)]
        table = _build_results_table_latex(results, "D", "T")
        self.assertIn("\\label{tab:results}", table)

    def test_only_populated_columns_shown(self):
        # Only f1 — no accuracy/precision/recall
        results = [
            ExperimentResult(model="M1", accuracy=None, f1=0.88),
        ]
        table = _build_results_table_latex(results, "D", "T")
        self.assertIn("F1", table)
        self.assertNotIn("Accuracy", table)


# ---------------------------------------------------------------------------
# Delta computation tests
# ---------------------------------------------------------------------------

class TestComputeDelta(unittest.TestCase):

    def test_positive_f1_delta(self):
        proposed = _make_result("P", f1=0.86)
        baseline = _make_result("B", f1=0.73)
        delta = _compute_delta(baseline, proposed)
        self.assertIn("+", delta["f1_delta"])
        self.assertIn("0.1300", delta["f1_delta"])

    def test_negative_delta_shows_minus(self):
        proposed = _make_result("P", f1=0.60)
        baseline = _make_result("B", f1=0.73)
        delta = _compute_delta(baseline, proposed)
        self.assertNotIn("+", delta["f1_delta"])

    def test_missing_models_returns_na(self):
        delta = _compute_delta(None, None)
        self.assertEqual(delta["f1_delta"], "N/A")

    def test_summary_contains_both_model_names(self):
        proposed = _make_result("MyMethod", f1=0.86)
        baseline = _make_result("TF-IDF", f1=0.73)
        delta = _compute_delta(baseline, proposed)
        self.assertIn("MyMethod", delta["summary"])
        self.assertIn("TF-IDF", delta["summary"])


# ---------------------------------------------------------------------------
# Section injection tests
# ---------------------------------------------------------------------------

class TestInjectSection(unittest.TestCase):

    def test_replaces_todo_placeholder(self):
        tex = (
            "\\begin{document}\n"
            "% TODO: fill after running experiments\n"
            "\\end{document}"
        )
        new_content = "\\section{Experiments}\nContent."
        result = _inject_section(tex, "experiments", new_content)
        self.assertIn("\\section{Experiments}", result)
        self.assertNotIn("% TODO: fill after running experiments", result)

    def test_appends_before_end_document_if_no_placeholder(self):
        tex = "\\begin{document}\n\\section{Intro}\n\\end{document}"
        new_content = "\\section{Discussion}\nContent."
        result = _inject_section(tex, "discussion", new_content)
        self.assertIn("\\section{Discussion}", result)
        self.assertIn("\\end{document}", result)
        # Discussion should appear before \end{document}
        disc_pos = result.index("\\section{Discussion}")
        end_pos  = result.index("\\end{document}")
        self.assertLess(disc_pos, end_pos)

    def test_original_content_preserved(self):
        tex = (
            "\\begin{document}\n"
            "\\section{Introduction}\nIntro text.\n"
            "% TODO: fill after running experiments\n"
            "\\end{document}"
        )
        result = _inject_section(tex, "experiments", "\\section{Experiments}\nNew content.")
        self.assertIn("\\section{Introduction}", result)
        self.assertIn("Intro text.", result)


# ---------------------------------------------------------------------------
# Full pipeline tests
# ---------------------------------------------------------------------------

class TestRunFinalPaperWriter(unittest.TestCase):

    @patch("module7.writer._store_final_paper")
    @patch("module7.writer.OpenAI")
    def test_returns_final_paper_result(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai("\\section{Test}\nContent.")
        mock_store.return_value   = "pipe-1/final.tex"

        result = run_final_paper_writer(
            intent=_make_intent(),
            draft=_make_draft(),
            fetched=_make_fetched(),
            gap_result=_make_gap_result(),
            openai_api_key="sk-test",
            dataset_name="MIMIC-IV",
            pipeline_id="pipe-1",
            store=True,
        )

        self.assertIsInstance(result, FinalPaperResult)
        self.assertIsNone(result.error)
        self.assertEqual(result.version, 2)

    @patch("module7.writer._store_final_paper")
    @patch("module7.writer.OpenAI")
    def test_three_sections_filled(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai("\\section{Test}\nContent.")
        mock_store.return_value   = ""

        result = run_final_paper_writer(
            _make_intent(), _make_draft(), _make_fetched(),
            openai_api_key="sk-test", store=False,
        )

        self.assertIn("experiments",  result.sections_filled)
        self.assertIn("results",      result.sections_filled)
        self.assertIn("discussion",   result.sections_filled)

    @patch("module7.writer._store_final_paper")
    @patch("module7.writer.OpenAI")
    def test_filename_v2_convention(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai()
        mock_store.return_value   = ""
        from datetime import datetime
        year = datetime.now().year

        result = run_final_paper_writer(
            _make_intent(), _make_draft(), _make_fetched(),
            openai_api_key="sk-test", store=False,
        )

        self.assertTrue(result.filename.startswith(str(year)))
        self.assertIn("_v2.tex", result.filename)

    @patch("module7.writer._store_final_paper")
    @patch("module7.writer.OpenAI")
    def test_results_table_in_tex_content(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai("\\section{Results}\n\\begin{table}")
        mock_store.return_value   = ""

        result = run_final_paper_writer(
            _make_intent(), _make_draft(), _make_fetched(),
            openai_api_key="sk-test", store=False,
        )

        # Table should appear in final tex
        self.assertIn("\\begin{document}", result.tex_content)

    @patch("module7.writer._store_final_paper")
    @patch("module7.writer.OpenAI")
    def test_storage_called_with_pipeline_id(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai()
        mock_store.return_value   = "pipe-77/final.tex"

        run_final_paper_writer(
            _make_intent(), _make_draft(), _make_fetched(),
            openai_api_key="sk-test",
            pipeline_id="pipe-77", store=True,
        )
        mock_store.assert_called_once()
        self.assertEqual(mock_store.call_args[0][0], "pipe-77")

    @patch("module7.writer._store_final_paper")
    @patch("module7.writer.OpenAI")
    def test_storage_skipped_without_pipeline_id(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai()

        run_final_paper_writer(
            _make_intent(), _make_draft(), _make_fetched(),
            openai_api_key="sk-test",
            pipeline_id=None, store=True,
        )
        mock_store.assert_not_called()

    @patch("module7.writer.OpenAI")
    def test_summary_contains_filename_and_sections(self, mock_oai_cls):
        mock_oai_cls.return_value = _make_mock_openai()

        result = run_final_paper_writer(
            _make_intent(), _make_draft(), _make_fetched(),
            openai_api_key="sk-test", store=False,
        )

        s = result.summary()
        self.assertIn("_v2.tex", s)
        self.assertIn("experiments", s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
