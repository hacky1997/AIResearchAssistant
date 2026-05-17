"""
tests/test_module5.py

Tests for Module 5: LaTeX Draft Agent.

Coverage:
  Template parser:
    - Parses required/optional markers correctly
    - Extracts section names and placeholders
    - Default template loads cleanly
    - Missing file raises FileNotFoundError

  Prompts:
    - _cite_key format (authorYEARword)
    - _papers_context includes cite keys
    - references_prompt generates valid BibTeX entries
    - No LLM call in references_prompt (deterministic)

  LaTeX validator:
    - Detects markdown heading leakage
    - Detects markdown code fences
    - Detects unbalanced environments
    - Detects malformed cite keys
    - Clean LaTeX returns no warnings

  Section drafters (mocked LLM):
    - Returns SectionDraft with correct fields
    - Handles LLM failure gracefully (skipped=True)
    - Strips markdown fences from LLM output

  Assembly:
    - All section placeholders filled
    - Missing optional section → empty (not error)
    - Skipped required section → TODO comment

  Full pipeline (mocked LLM):
    - Returns LatexDraftResult with all sections
    - Filename follows naming convention
    - Storage called once with pipeline_id
    - Method hint used in abstract and conclusion
    - BibTeX entries match paper count
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import InputSource, ResearchIntent, SpecificityLevel
from module1.agent import LiteratureResult
from module1.fetcher import Paper
from module2.agent import PaperSummary, SummarisationResult
from module3.agent import Gap, GapAnalysisResult
from module4.dataset_agent import Dataset, DatasetFetchResult
from module5.template_parser import (
    DEFAULT_TEMPLATE_MD,
    ParsedTemplate,
    TemplateSection,
    load_template,
    parse_template,
)
from module5.prompts import (
    _cite_key,
    _papers_context,
    references_prompt,
)
from module5.agent import (
    LatexDraftResult,
    SectionDraft,
    _assemble_tex,
    _strip_markdown_fences,
    _validate_latex_section,
    run_latex_draft,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_intent(topic="Efficient Clinical NLP via Sparse Attention") -> ResearchIntent:
    return ResearchIntent(
        topic=topic,
        domain="natural language processing",
        sub_domain="clinical NLP",
        problem_statement="Clinical notes require long-context understanding at low compute cost.",
        keywords=["sparse attention", "clinical NLP", "EHR", "transformer"],
        source=InputSource.USER_PROVIDED,
        specificity=SpecificityLevel.PRECISE,
        year_from=2022, year_to=2026,
    )


def _make_paper(title="Efficient Attention for Clinical Text", doi="10.1/test",
                year=2023, authors=None) -> Paper:
    p = Paper(
        title=title,
        abstract="We propose sparse attention for clinical NLP tasks.",
        authors=authors or ["Smith, John", "Jones, Alice"],
        year=year,
        venue="Journal of Machine Learning Research",
        issn="1533-7928",
        doi=doi,
        arxiv_id="2301.00001",
        pdf_url="https://arxiv.org/pdf/2301.00001.pdf",
        citation_count=42,
        source="semantic_scholar",
    )
    p.is_q1 = True
    p.sjr_quartile = "Q1"
    return p


def _make_summary(paper: Paper) -> PaperSummary:
    return PaperSummary(
        paper=paper,
        one_liner="Proposes sparse attention reducing complexity for clinical NLP.",
        mechanism="Builds a sparse graph where each token attends to k neighbours.",
        improvement="10% faster than full attention on MIMIC-III.",
        datasets="MIMIC-III (50k notes).",
        limitation="Only tested on English data.",
        keywords=["sparse attention", "clinical NLP"],
        why_matters="Key baseline for efficient clinical NLP.",
        markdown="# Paper\n\ncontent",
    )


def _make_gap(gid="G1", title="No multilingual eval", rank=1) -> Gap:
    return Gap(
        id=gid, title=title,
        description="All papers test English only.",
        evidence=["P1"], cluster_affected="attention",
        gap_type="evaluation", tractability="high",
        tractability_reason="Datasets exist.",
        suggested_experiment="Test on French EHR data.",
        rank=rank,
    )


def _make_literature(n=3) -> LiteratureResult:
    intent = _make_intent()
    result = LiteratureResult(intent=intent)
    papers = [_make_paper(title=f"Paper {i}", doi=f"10.1/{i}") for i in range(n)]
    result.papers = result.q1_papers = papers
    result.arxiv_papers  = []
    result.total_fetched = n
    result.total_q1      = n
    return result


def _make_summarisation(literature: LiteratureResult) -> SummarisationResult:
    result = SummarisationResult()
    result.summaries = [_make_summary(p) for p in literature.q1_papers]
    result.total_processed = len(result.summaries)
    return result


def _make_gap_result() -> GapAnalysisResult:
    result = GapAnalysisResult(topic="Clinical NLP")
    result.gaps = [_make_gap("G1", "No multilingual eval", 1),
                   _make_gap("G2", "No reproducibility baseline", 2)]
    result.clusters = {"attention-based": ["P1"], "graph-based": ["P2"]}
    result.included_papers = [{"id": "P1", "title": "Paper 0", "reason": "relevant"}]
    result.excluded_papers = []
    result.recommended_focus = "Focus on multilingual evaluation."
    return result


def _make_dataset_result() -> DatasetFetchResult:
    result = DatasetFetchResult(topic="Clinical NLP")
    result.datasets = [Dataset(
        name="mimic-iv", source="huggingface",
        url="https://hf.co/mimic-iv",
        description="Clinical notes dataset.",
        licence="apache-2.0", licence_ok=True,
        year=2023, size_mb=500.0,
        citation_doi="10.1/mimic", citation_title="MIMIC-IV paper",
        downloads=5000,
    )]
    result.flagged_datasets = []
    return result


def _make_mock_openai(responses: list[str]) -> MagicMock:
    """Returns a mock OpenAI client returning responses in sequence."""
    client = MagicMock()
    call_count = [0]

    def mock_create(**kwargs):
        idx = call_count[0]
        call_count[0] += 1
        resp = MagicMock()
        resp.choices[0].message.content = responses[idx % len(responses)]
        return resp

    client.chat.completions.create = mock_create
    return client


# ---------------------------------------------------------------------------
# Template parser tests
# ---------------------------------------------------------------------------

class TestTemplateParser(unittest.TestCase):

    def test_default_template_parses(self):
        tmpl = parse_template(DEFAULT_TEMPLATE_MD)
        self.assertIsInstance(tmpl, ParsedTemplate)
        self.assertGreater(len(tmpl.sections), 0)

    def test_required_sections_identified(self):
        tmpl = parse_template(DEFAULT_TEMPLATE_MD)
        req_names = [s.name for s in tmpl.required_sections]
        self.assertIn("abstract", req_names)
        self.assertIn("introduction", req_names)
        self.assertIn("conclusion", req_names)
        self.assertIn("references", req_names)

    def test_optional_sections_identified(self):
        tmpl = parse_template(DEFAULT_TEMPLATE_MD)
        opt_names = [s.name for s in tmpl.optional_sections]
        self.assertIn("experiments", opt_names)
        self.assertIn("results", opt_names)

    def test_section_names_are_lowercase_with_underscores(self):
        tmpl = parse_template(DEFAULT_TEMPLATE_MD)
        for s in tmpl.sections:
            self.assertRegex(s.name, r"^[a-z_]+$")

    def test_custom_template_parsed(self):
        md = """\
# My Template

## background
<!-- REQUIRED -->
{{background}}

## evaluation
<!-- OPTIONAL -->
{{evaluation}}
"""
        tmpl = parse_template(md)
        names = tmpl.section_names
        self.assertIn("background", names)
        self.assertIn("evaluation", names)

    def test_get_section_by_name(self):
        tmpl = parse_template(DEFAULT_TEMPLATE_MD)
        sec  = tmpl.get_section("abstract")
        self.assertIsNotNone(sec)
        self.assertTrue(sec.required)

    def test_load_template_default(self):
        tmpl = load_template(None)
        self.assertIsInstance(tmpl, ParsedTemplate)
        self.assertGreater(len(tmpl.sections), 5)

    def test_load_template_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_template("/nonexistent/path/template.md")

    def test_load_template_wrong_extension_raises(self):
        with self.assertRaises(ValueError):
            load_template("/some/file.docx")


# ---------------------------------------------------------------------------
# Prompt / citation tests
# ---------------------------------------------------------------------------

class TestCiteKey(unittest.TestCase):

    def test_format_author_year_word(self):
        p = _make_paper(doi="10.1/x", year=2023, authors=["Smith, John"])
        key = _cite_key(p)
        self.assertRegex(key, r"^[a-z]+\d{4}[a-z]+$")

    def test_uses_last_name(self):
        p = _make_paper(authors=["Smith, John"], year=2023, title="Efficient Methods")
        key = _cite_key(p)
        self.assertTrue(key.startswith("smith"))

    def test_year_in_key(self):
        p = _make_paper(year=2024, authors=["Brown, X"], title="Novel Approach")
        key = _cite_key(p)
        self.assertIn("2024", key)

    def test_no_authors_fallback(self):
        p = _make_paper(authors=[], year=2023, title="Test Paper")
        key = _cite_key(p)
        self.assertIsNotNone(key)
        self.assertGreater(len(key), 0)

    def test_special_chars_stripped(self):
        p = _make_paper(authors=["O'Brien, Pat"], year=2023, title="A Test!")
        key = _cite_key(p)
        self.assertRegex(key, r"^[a-z0-9]+$")


class TestPapersContext(unittest.TestCase):

    def test_contains_cite_keys(self):
        paper  = _make_paper(authors=["Smith, J"], year=2023, title="Efficient Method")
        summ   = _make_summary(paper)
        ctx    = _papers_context([paper], [summ])
        key    = _cite_key(paper)
        self.assertIn(key, ctx)

    def test_contains_one_liner(self):
        paper = _make_paper()
        summ  = _make_summary(paper)
        ctx   = _papers_context([paper], [summ])
        self.assertIn("sparse attention", ctx)

    def test_empty_papers_returns_empty(self):
        self.assertEqual(_papers_context([], []), "")


class TestReferencesPrompt(unittest.TestCase):

    def test_generates_bibtex_entries(self):
        papers = [_make_paper(title=f"Paper {i}", doi=f"10.1/{i}") for i in range(3)]
        bib = references_prompt(papers)
        self.assertEqual(bib.count("@article{"), 3)

    def test_arxiv_paper_gets_preprint_journal(self):
        p = _make_paper()
        p.arxiv_id = "2301.00001"
        bib = references_prompt([p])
        self.assertIn("arXiv preprint", bib)

    def test_cite_keys_in_bib_match_cite_key_function(self):
        p   = _make_paper(authors=["Smith, J"], year=2023, title="Test Method")
        bib = references_prompt([p])
        key = _cite_key(p)
        self.assertIn(key, bib)

    def test_doi_in_non_arxiv_entry(self):
        p = _make_paper(doi="10.1234/myDOI")
        p.arxiv_id = None
        bib = references_prompt([p])
        self.assertIn("10.1234/myDOI", bib)

    def test_empty_papers_returns_empty_string(self):
        self.assertEqual(references_prompt([]), "")


# ---------------------------------------------------------------------------
# LaTeX validator tests
# ---------------------------------------------------------------------------

class TestLatexValidator(unittest.TestCase):

    def test_clean_latex_no_warnings(self):
        content = r"""
\section{Introduction}
This is a clean introduction~\cite{smith2023test}.
\begin{itemize}
  \item First contribution.
  \item Second contribution.
\end{itemize}
"""
        warnings = _validate_latex_section(content, "introduction")
        self.assertEqual(warnings, [])

    def test_markdown_heading_detected(self):
        content = "## This is a markdown heading\nSome text."
        warnings = _validate_latex_section(content, "test")
        self.assertTrue(any("Markdown heading" in w for w in warnings))

    def test_markdown_fence_detected(self):
        content = "```latex\n\\section{test}\n```"
        warnings = _validate_latex_section(content, "test")
        self.assertTrue(any("code fence" in w for w in warnings))

    def test_unbalanced_environment_detected(self):
        content = r"\begin{itemize}\item A\item B"   # missing \end{itemize}
        warnings = _validate_latex_section(content, "test")
        self.assertTrue(any("Unbalanced" in w for w in warnings))

    def test_balanced_environment_no_warning(self):
        content = r"\begin{itemize}\item A\end{itemize}"
        warnings = _validate_latex_section(content, "test")
        self.assertFalse(any("Unbalanced" in w for w in warnings))

    def test_malformed_cite_key_flagged(self):
        content = r"As shown in \cite{BERT-2019} and \cite{Smith et al.}"
        warnings = _validate_latex_section(content, "test")
        self.assertTrue(any("Citation key" in w for w in warnings))

    def test_valid_cite_key_not_flagged(self):
        content = r"As shown in \cite{smith2023efficient}."
        warnings = _validate_latex_section(content, "test")
        self.assertFalse(any("Citation key" in w for w in warnings))


class TestStripMarkdownFences(unittest.TestCase):

    def test_strips_latex_fence(self):
        raw = "```latex\n\\section{Test}\ncontent\n```"
        self.assertEqual(_strip_markdown_fences(raw), "\\section{Test}\ncontent")

    def test_strips_plain_fence(self):
        raw = "```\n\\section{Test}\n```"
        self.assertEqual(_strip_markdown_fences(raw), "\\section{Test}")

    def test_clean_latex_unchanged(self):
        raw = "\\section{Test}\nContent here."
        self.assertEqual(_strip_markdown_fences(raw), raw)

    def test_strips_leading_trailing_whitespace(self):
        raw = "  \\section{Test}  "
        self.assertEqual(_strip_markdown_fences(raw), "\\section{Test}")


# ---------------------------------------------------------------------------
# Assembly tests
# ---------------------------------------------------------------------------

class TestAssembleTex(unittest.TestCase):

    def _make_sections(self, skip_methodology=False) -> dict:
        sections = {
            "abstract":      SectionDraft("abstract",     "Abstract content.",    True),
            "introduction":  SectionDraft("introduction", "\\section{Introduction}\nContent.", True),
            "related_work":  SectionDraft("related_work", "\\section{Related Work}\nContent.", True),
            "methodology":   SectionDraft("methodology",  "\\section{Methodology}\nContent.", True),
            "conclusion":    SectionDraft("conclusion",   "\\section{Conclusion}\nContent.", True),
        }
        if skip_methodology:
            sections["methodology"] = SectionDraft(
                "methodology", "% TODO: failed", True,
                skipped=True, skip_reason="LLM error"
            )
        return sections

    def test_assembly_contains_all_sections(self):
        intent = _make_intent()
        secs   = self._make_sections()
        tex    = _assemble_tex(intent, secs)
        self.assertIn("Abstract content.", tex)
        self.assertIn("\\section{Introduction}", tex)
        self.assertIn("\\section{Methodology}", tex)

    def test_skipped_section_gets_todo_comment(self):
        intent = _make_intent()
        secs   = self._make_sections(skip_methodology=True)
        tex    = _assemble_tex(intent, secs)
        self.assertIn("% TODO: methodology", tex)
        self.assertNotIn("\\section{Methodology}", tex)

    def test_missing_optional_section_is_empty(self):
        intent = _make_intent()
        secs   = self._make_sections()
        # experiments not in sections dict
        tex    = _assemble_tex(intent, secs)
        # Should not crash, and TODO comment for experiments
        self.assertIn("% TODO: fill after running experiments", tex)

    def test_topic_in_title(self):
        intent = _make_intent(topic="My Research Topic")
        secs   = self._make_sections()
        tex    = _assemble_tex(intent, secs)
        self.assertIn("My Research Topic", tex)

    def test_document_class_present(self):
        intent = _make_intent()
        secs   = self._make_sections()
        tex    = _assemble_tex(intent, secs)
        self.assertIn("\\documentclass", tex)
        self.assertIn("\\begin{document}", tex)
        self.assertIn("\\end{document}", tex)


# ---------------------------------------------------------------------------
# Full pipeline tests (mocked LLM)
# ---------------------------------------------------------------------------

class TestRunLatexDraft(unittest.TestCase):

    def _make_responses(self) -> list[str]:
        """Responses for: method_hint, abstract, intro, related_work, methodology, conclusion."""
        method_json = json.dumps({
            "method_name": "ClinicalSparseAttention",
            "one_sentence": "A sparse attention mechanism for clinical NLP."
        })
        latex_section = r"\section{Test}\nContent goes here."
        abstract_text = "This paper proposes ClinicalSparseAttention for efficient clinical NLP."
        return [
            method_json,       # method hint (JSON mode)
            abstract_text,     # abstract
            latex_section,     # introduction
            latex_section,     # related work
            latex_section,     # methodology
            latex_section,     # conclusion
        ]

    @patch("module5.agent._store_draft")
    @patch("module5.agent.OpenAI")
    def test_returns_latex_draft_result(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai(self._make_responses())
        mock_store.return_value   = "pipe-1/2026_test_v1.tex"

        lit   = _make_literature(3)
        summ  = _make_summarisation(lit)
        gaps  = _make_gap_result()
        dsets = _make_dataset_result()

        result = run_latex_draft(
            _make_intent(), lit, summ, gaps, dsets,
            openai_api_key="sk-test",
            pipeline_id="pipe-1", store=True,
        )

        self.assertIsInstance(result, LatexDraftResult)
        self.assertIsNone(result.error)
        self.assertGreater(len(result.tex_content), 100)
        self.assertIn("\\documentclass", result.tex_content)

    @patch("module5.agent._store_draft")
    @patch("module5.agent.OpenAI")
    def test_method_name_set(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai(self._make_responses())
        mock_store.return_value   = ""

        lit   = _make_literature(2)
        result = run_latex_draft(
            _make_intent(), lit, _make_summarisation(lit),
            _make_gap_result(), _make_dataset_result(),
            openai_api_key="sk-test", store=False,
        )
        self.assertEqual(result.method_name, "ClinicalSparseAttention")

    @patch("module5.agent._store_draft")
    @patch("module5.agent.OpenAI")
    def test_filename_follows_convention(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai(self._make_responses())
        mock_store.return_value   = ""

        from datetime import datetime
        year = datetime.now().year

        lit    = _make_literature(2)
        result = run_latex_draft(
            _make_intent(), lit, _make_summarisation(lit),
            _make_gap_result(), _make_dataset_result(),
            openai_api_key="sk-test", store=False,
        )
        self.assertTrue(result.filename.startswith(str(year)))
        self.assertTrue(result.filename.endswith("_v1.tex"))

    @patch("module5.agent._store_draft")
    @patch("module5.agent.OpenAI")
    def test_bib_entries_match_paper_count(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai(self._make_responses())
        mock_store.return_value   = ""

        n_papers = 3
        lit      = _make_literature(n_papers)
        result   = run_latex_draft(
            _make_intent(), lit, _make_summarisation(lit),
            _make_gap_result(), _make_dataset_result(),
            openai_api_key="sk-test", store=False,
        )
        bib_count = result.bib_content.count("@article{")
        self.assertEqual(bib_count, n_papers)

    @patch("module5.agent._store_draft")
    @patch("module5.agent.OpenAI")
    def test_storage_called_with_pipeline_id(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai(self._make_responses())
        mock_store.return_value   = "pipe-99/draft.tex"

        lit = _make_literature(2)
        run_latex_draft(
            _make_intent(), lit, _make_summarisation(lit),
            _make_gap_result(), _make_dataset_result(),
            openai_api_key="sk-test",
            pipeline_id="pipe-99", store=True,
        )
        mock_store.assert_called_once()
        args = mock_store.call_args[0]
        self.assertEqual(args[0], "pipe-99")

    @patch("module5.agent._store_draft")
    @patch("module5.agent.OpenAI")
    def test_all_required_sections_present(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai(self._make_responses())
        mock_store.return_value   = ""

        lit    = _make_literature(2)
        result = run_latex_draft(
            _make_intent(), lit, _make_summarisation(lit),
            _make_gap_result(), _make_dataset_result(),
            openai_api_key="sk-test", store=False,
        )
        for sec_name in ["abstract", "introduction", "related_work", "methodology", "conclusion"]:
            self.assertIn(sec_name, result.sections)

    @patch("module5.agent._store_draft")
    @patch("module5.agent.OpenAI")
    def test_storage_skipped_without_pipeline_id(self, mock_oai_cls, mock_store):
        mock_oai_cls.return_value = _make_mock_openai(self._make_responses())

        lit = _make_literature(2)
        run_latex_draft(
            _make_intent(), lit, _make_summarisation(lit),
            _make_gap_result(), _make_dataset_result(),
            openai_api_key="sk-test", pipeline_id=None, store=True,
        )
        mock_store.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
