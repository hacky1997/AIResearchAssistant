"""
tests/test_module2.py

Tests for Module 2: Feynman Summarisation Agent.

Coverage:
  - Prompt generation (correct fields, no abstract copying instruction)
  - Markdown renderer (all sections present, DOI linked)
  - PaperSummary.to_db_row (correct shape)
  - _summarise_paper (mocked LLM — success, short abstract, LLM failure)
  - Faithfulness check integration (pass and fail paths)
  - Combined markdown builder (Q1 first, sorted by citations, preprints section)
  - run_summarisation (end-to-end with mocked LLM, concurrency, storage skipped)
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import InputSource, ResearchIntent, SpecificityLevel
from module1.agent import LiteratureResult
from module1.fetcher import Paper
from module2.prompts import (
    faithfulness_check_prompt,
    markdown_render_prompt,
    summary_system_prompt,
    summary_user_prompt,
)
from module2.agent import (
    PaperSummary,
    SummarisationResult,
    _build_combined_md,
    _summarise_paper,
    run_summarisation,
    ABSTRACT_MINIMUM,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_paper(
    title="Efficient Transformers for Long Documents",
    doi="10.1234/test",
    issn="1533-7928",
    year=2023,
    abstract="We propose a method that reduces attention complexity from O(n^2) to O(n log n) "
             "using a sparse attention pattern. We evaluate on the Long Range Arena benchmark "
             "and achieve state-of-the-art results on 4 out of 6 tasks, with a 3x speedup "
             "over full attention. A limitation is that our method requires task-specific "
             "hyperparameter tuning. We use the Long Range Arena dataset (6 tasks, 1M tokens).",
    citation_count=120,
    is_q1=True,
    source="semantic_scholar",
) -> Paper:
    p = Paper(
        title=title,
        abstract=abstract,
        authors=["Alice Smith", "Bob Jones", "Carol White"],
        year=year,
        venue="Journal of Machine Learning Research",
        issn=issn,
        doi=doi,
        arxiv_id="2301.12345",
        pdf_url="https://arxiv.org/pdf/2301.12345.pdf",
        citation_count=citation_count,
        source=source,
    )
    p.is_q1 = is_q1
    p.sjr_quartile = "Q1" if is_q1 else "preprint"
    return p


def _make_intent() -> ResearchIntent:
    return ResearchIntent(
        topic="Efficient Transformers for Long Documents",
        domain="natural language processing",
        sub_domain="efficient attention",
        problem_statement="Attention is quadratic in sequence length.",
        keywords=["transformers", "attention", "efficiency"],
        source=InputSource.USER_PROVIDED,
        specificity=SpecificityLevel.PRECISE,
        year_from=2022,
        year_to=2026,
    )


def _make_literature(papers=None, q1=None, arxiv=None) -> LiteratureResult:
    intent = _make_intent()
    result = LiteratureResult(intent=intent)
    result.papers       = papers if papers is not None else [_make_paper()]
    result.q1_papers    = q1    if q1    is not None else [_make_paper()]
    result.arxiv_papers = arxiv if arxiv is not None else []
    result.total_fetched = len(result.papers)
    result.total_q1      = len(result.q1_papers)
    return result


def _mock_summary_response() -> dict:
    return {
        "one_liner": "This paper proposes sparse attention to reduce Transformer complexity from quadratic to linearithmic.",
        "mechanism": "The method constructs a sparse attention graph where each token attends to its k nearest neighbours "
                     "plus a set of global tokens. This reduces the number of attention operations from O(n^2) to O(n log n) "
                     "without sacrificing long-range dependencies for most tasks.",
        "improvement": "Achieves state-of-the-art on 4/6 Long Range Arena tasks with 3x speedup over full attention baseline.",
        "datasets": "Long Range Arena benchmark (6 tasks, sequences up to 16,000 tokens, ~1M total tokens).",
        "limitation": "Requires task-specific hyperparameter tuning for the sparsity pattern, limiting plug-and-play use.",
        "keywords": ["sparse attention", "efficient transformers", "long-range arena", "linearithmic complexity"],
        "why_this_paper_matters": "Sets a new efficiency baseline for long-document tasks. "
                                  "Essential reading before designing any long-context architecture.",
    }


def _mock_faithfulness_pass() -> dict:
    return {"passed": True, "issues": []}


def _mock_faithfulness_fail() -> dict:
    return {
        "passed": False,
        "issues": ["Summary claims 5x speedup but abstract states 3x."],
    }


def _make_mock_client(responses: list[dict]) -> MagicMock:
    """Returns a mock AsyncOpenAI client."""
    client = MagicMock()
    msg = MagicMock()
    msg.content = None   # will be set per call
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]

    call_count = [0]

    async def mock_create(**kwargs):
        idx = call_count[0]
        call_count[0] += 1
        r_data = responses[idx % len(responses)]
        resp.choices[0].message.content = json.dumps(r_data)
        return resp

    client.chat.completions.create = mock_create
    return client


# ---------------------------------------------------------------------------
# Prompt tests
# ---------------------------------------------------------------------------

class TestPrompts(unittest.TestCase):

    def test_system_prompt_contains_no_copy_rule(self):
        prompt = summary_system_prompt()
        self.assertIn("Never copy", prompt)

    def test_system_prompt_requires_json_output(self):
        prompt = summary_system_prompt()
        self.assertIn("JSON", prompt)

    def test_user_prompt_contains_all_json_fields(self):
        prompt = summary_user_prompt(
            title="Test Paper",
            abstract="An abstract about something.",
            authors=["Alice"],
            year=2023,
            venue="JMLR",
        )
        for field in ["one_liner", "mechanism", "improvement",
                      "datasets", "limitation", "keywords",
                      "why_this_paper_matters"]:
            self.assertIn(field, prompt)

    def test_user_prompt_truncates_long_author_list(self):
        prompt = summary_user_prompt(
            title="T", abstract="A" * 100,
            authors=["A", "B", "C", "D", "E", "F"],
            year=2023, venue="V",
        )
        self.assertIn("et al.", prompt)

    def test_faithfulness_prompt_contains_both_inputs(self):
        prompt = faithfulness_check_prompt(
            summary_json='{"one_liner": "test"}',
            abstract="The original abstract text.",
        )
        self.assertIn("test", prompt)
        self.assertIn("original abstract", prompt)

    def test_faithfulness_prompt_requires_json_output(self):
        prompt = faithfulness_check_prompt("{}", "abstract")
        self.assertIn("passed", prompt)
        self.assertIn("issues", prompt)


# ---------------------------------------------------------------------------
# Markdown renderer tests
# ---------------------------------------------------------------------------

class TestMarkdownRenderer(unittest.TestCase):

    def _render(self, **overrides) -> str:
        summary_data = _mock_summary_response()
        paper_meta = {
            "title": "Test Paper",
            "authors": ["Alice", "Bob"],
            "year": 2023,
            "venue": "JMLR",
            "doi": "10.1234/test",
            "is_q1": True,
            "citation_count": 42,
            "source": "semantic_scholar",
        }
        summary_data.update(overrides)
        return markdown_render_prompt(summary_data, paper_meta)

    def test_all_sections_present(self):
        md = self._render()
        for section in ["In One Line", "How It Works", "What It Improves",
                        "Data Used", "Known Limitation", "Why Read This"]:
            self.assertIn(section, md)

    def test_doi_is_linked(self):
        md = self._render()
        self.assertIn("https://doi.org/10.1234/test", md)

    def test_q1_badge_present(self):
        md = self._render()
        self.assertIn("✅", md)

    def test_keywords_rendered(self):
        md = self._render()
        self.assertIn("`sparse attention`", md)


# ---------------------------------------------------------------------------
# PaperSummary tests
# ---------------------------------------------------------------------------

class TestPaperSummary(unittest.TestCase):

    def _make_summary(self) -> PaperSummary:
        return PaperSummary(
            paper=_make_paper(),
            one_liner="A one-liner.",
            mechanism="The mechanism.",
            improvement="An improvement.",
            datasets="Dataset X (10k samples).",
            limitation="A limitation.",
            keywords=["kw1", "kw2"],
            why_matters="Why it matters.",
            markdown="# Title\n\ncontent",
        )

    def test_to_db_row_shape(self):
        s = self._make_summary()
        row = s.to_db_row("pipe-123", 42)
        self.assertEqual(row["pipeline_id"], "pipe-123")
        self.assertEqual(row["paper_id"], 42)
        self.assertIn("summary_md", row)
        self.assertIn("word_count", row)

    def test_to_db_row_no_paper_id(self):
        s = self._make_summary()
        row = s.to_db_row("pipe-123", None)
        self.assertIsNone(row["paper_id"])

    def test_word_count_is_positive(self):
        s = self._make_summary()
        row = s.to_db_row("pipe-123", 1)
        self.assertGreater(row["word_count"], 0)


# ---------------------------------------------------------------------------
# _summarise_paper tests (async, mocked LLM)
# ---------------------------------------------------------------------------

class TestSummarisePaper(unittest.IsolatedAsyncioTestCase):

    async def test_successful_summarisation(self):
        client = _make_mock_client([
            _mock_summary_response(),
            _mock_faithfulness_pass(),
        ])
        sem = asyncio.Semaphore(5)
        result = await _summarise_paper(client, _make_paper(), sem)

        self.assertIsNone(result.error)
        self.assertTrue(result.faithfulness_ok)
        self.assertIn("sparse attention", result.one_liner)
        self.assertGreater(len(result.markdown), 100)

    async def test_short_abstract_skipped(self):
        paper = _make_paper(abstract="Too short.")
        client = MagicMock()   # should never be called
        sem = asyncio.Semaphore(5)
        result = await _summarise_paper(client, paper, sem)

        self.assertEqual(result.error, "abstract_too_short")
        self.assertIn("not available", result.one_liner)

    async def test_llm_failure_returns_error_summary(self):
        # Client raises on every call
        client = MagicMock()
        async def fail(**kwargs):
            raise Exception("API error")
        client.chat.completions.create = fail

        sem = asyncio.Semaphore(5)
        result = await _summarise_paper(client, _make_paper(), sem)

        self.assertEqual(result.error, "llm_call_failed")
        self.assertIn("failed", result.markdown)

    async def test_faithfulness_failure_flagged_not_discarded(self):
        client = _make_mock_client([
            _mock_summary_response(),
            _mock_faithfulness_fail(),
        ])
        sem = asyncio.Semaphore(5)
        result = await _summarise_paper(client, _make_paper(), sem)

        # Summary still returned — just flagged
        self.assertIsNone(result.error)
        self.assertFalse(result.faithfulness_ok)
        self.assertEqual(len(result.faithfulness_issues), 1)
        self.assertIn("3x", result.faithfulness_issues[0])


# ---------------------------------------------------------------------------
# Combined markdown builder tests
# ---------------------------------------------------------------------------

class TestCombinedMarkdown(unittest.TestCase):

    def _make_summary(self, title, citation_count=10, is_q1=True) -> PaperSummary:
        p = _make_paper(title=title, citation_count=citation_count, is_q1=is_q1)
        return PaperSummary(
            paper=p,
            one_liner=f"One liner for {title}.",
            mechanism="mech",
            improvement="improvement",
            datasets="dataset",
            limitation="limitation",
            keywords=["kw"],
            why_matters="matters",
            markdown=f"# {title}\n\ncontent\n",
        )

    def test_q1_papers_appear_before_preprints(self):
        q1  = self._make_summary("Q1 Paper", citation_count=50, is_q1=True)
        pre = self._make_summary("Preprint", citation_count=200, is_q1=False)
        md  = _build_combined_md([pre, q1], topic="test")

        q1_pos  = md.index("Q1 Paper")
        pre_pos = md.index("Preprint")
        self.assertLess(q1_pos, pre_pos)

    def test_q1_papers_sorted_by_citation_count(self):
        high = self._make_summary("High Citations", citation_count=500)
        low  = self._make_summary("Low Citations",  citation_count=10)
        md   = _build_combined_md([low, high], topic="test")

        high_pos = md.index("High Citations")
        low_pos  = md.index("Low Citations")
        self.assertLess(high_pos, low_pos)

    def test_combined_md_contains_topic(self):
        s  = self._make_summary("Paper One")
        md = _build_combined_md([s], topic="Efficient Transformers")
        self.assertIn("Efficient Transformers", md)

    def test_flagged_papers_show_warning(self):
        s = self._make_summary("Flagged Paper")
        s.faithfulness_ok = False
        md = _build_combined_md([s], topic="test")
        self.assertIn("⚠️", md)

    def test_empty_summaries_returns_valid_md(self):
        md = _build_combined_md([], topic="Empty Topic")
        self.assertIn("Empty Topic", md)


# ---------------------------------------------------------------------------
# run_summarisation integration test
# ---------------------------------------------------------------------------

class TestRunSummarisation(unittest.TestCase):

    @patch("module2.agent._store_summaries")
    @patch("module2.agent.AsyncOpenAI")
    def test_end_to_end_with_mocked_llm(self, mock_oai_cls, mock_store):
        # Build a mock AsyncOpenAI instance
        mock_client = MagicMock()
        mock_oai_cls.return_value = mock_client

        call_count = [0]
        responses = [_mock_summary_response(), _mock_faithfulness_pass()]

        async def mock_create(**kwargs):
            resp = MagicMock()
            data = responses[call_count[0] % len(responses)]
            call_count[0] += 1
            resp.choices[0].message.content = json.dumps(data)
            return resp

        mock_client.chat.completions.create = mock_create

        literature = _make_literature(
            q1=[_make_paper(title=f"Paper {i}", doi=f"10.1/{i}") for i in range(3)]
        )

        result = run_summarisation(
            literature=literature,
            openai_api_key="sk-test",
            pipeline_id="pipe-123",
            store=True,
        )

        self.assertIsInstance(result, SummarisationResult)
        self.assertEqual(result.total_processed, 3)
        self.assertEqual(result.total_failed, 0)
        self.assertIn("Literature Summaries", result.combined_md)
        mock_store.assert_called_once()

    @patch("module2.agent._store_summaries")
    @patch("module2.agent.AsyncOpenAI")
    def test_storage_skipped_without_pipeline_id(self, mock_oai_cls, mock_store):
        mock_client = MagicMock()
        mock_oai_cls.return_value = mock_client

        async def mock_create(**kwargs):
            resp = MagicMock()
            resp.choices[0].message.content = json.dumps(_mock_summary_response())
            return resp

        mock_client.chat.completions.create = mock_create

        literature = _make_literature()
        run_summarisation(literature, openai_api_key="sk-test", pipeline_id=None, store=True)
        mock_store.assert_not_called()

    @patch("module2.agent.AsyncOpenAI")
    def test_no_papers_returns_empty_result(self, mock_oai_cls):
        literature = _make_literature(papers=[], q1=[], arxiv=[])
        literature.total_fetched = 0
        literature.total_q1 = 0

        result = run_summarisation(literature, openai_api_key="sk-test", store=False)
        self.assertEqual(result.total_processed, 0)
        self.assertEqual(result.total_failed, 0)
        # combined_md is empty string when no papers provided (agent returns early)
        self.assertEqual(result.combined_md, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
