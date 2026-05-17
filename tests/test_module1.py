"""
tests/test_module1.py

Tests for Module 1: Literature Search Agent.

Coverage:
  - Scimago Q1 validator (ISSN lookup, title lookup, not_found)
  - Paper dataclass (year range filtering, to_dict)
  - Fetcher (SS response parsing, arXiv parsing)
  - Deduplication logic
  - Agent orchestration (mocked HTTP)
"""

from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Point scimago at the sample CSV for all tests.
# Use __file__ so this works regardless of where pytest is run from.
import module1.scimago as scimago_mod
scimago_mod._CSV_PATH = Path(__file__).parent.parent / "module1" / "data" / "scimago_sample.csv"
scimago_mod._load_db.cache_clear()


from module1.scimago import validate_journal, is_q1, get_sjr_score, ValidationResult
from module1.fetcher import Paper, _parse_ss_paper
from module1.agent import _deduplicate, _title_fingerprint
from module1.agent import _validate_papers, LiteratureResult, MIN_Q1_PAPERS
from core.models import ResearchIntent, InputSource, SpecificityLevel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_intent(topic="LLM fine-tuning for clinical NER", sub_domain="clinical NLP") -> ResearchIntent:
    return ResearchIntent(
        topic=topic,
        domain="natural language processing",
        sub_domain=sub_domain,
        problem_statement="Clinical notes contain domain-specific entities.",
        keywords=["BERT", "clinical NER", "fine-tuning"],
        source=InputSource.USER_PROVIDED,
        specificity=SpecificityLevel.PRECISE,
        year_from=2022,
        year_to=2026,
    )


def _make_paper(
    title="Test Paper",
    doi="10.1234/test",
    issn="1533-7928",
    year=2023,
    source="semantic_scholar",
) -> Paper:
    return Paper(
        title=title,
        abstract="An abstract.",
        authors=["Author One"],
        year=year,
        venue="Journal of Machine Learning Research",
        issn=issn,
        doi=doi,
        arxiv_id=None,
        pdf_url=None,
        citation_count=10,
        source=source,
    )


# ---------------------------------------------------------------------------
# Scimago validator tests
# ---------------------------------------------------------------------------

class TestScimagoValidator(unittest.TestCase):

    def test_q1_by_issn(self):
        # JMLR ISSN from sample CSV
        result = validate_journal(issn="1533-7928")
        self.assertTrue(result.is_q1)
        self.assertEqual(result.quartile, "Q1")
        self.assertEqual(result.method, "issn")

    def test_q1_by_issn_with_dashes(self):
        # ISSN formatting should be normalised
        result = validate_journal(issn="1533-7928")
        self.assertTrue(result.is_q1)

    def test_q1_by_issn_alternate(self):
        # JMLR has two ISSNs — test the other one
        result = validate_journal(issn="1532-4435")
        self.assertTrue(result.is_q1)

    def test_q2_journal(self):
        result = validate_journal(issn="1076-9757")
        self.assertFalse(result.is_q1)
        self.assertEqual(result.quartile, "Q2")

    def test_q1_by_title(self):
        result = validate_journal(title="Nature Machine Intelligence")
        self.assertTrue(result.is_q1)
        self.assertEqual(result.method, "title")

    def test_title_is_case_insensitive(self):
        result = validate_journal(title="NATURE MACHINE INTELLIGENCE")
        self.assertTrue(result.is_q1)

    def test_unknown_journal_not_found(self):
        result = validate_journal(issn="0000-0000", title="Fake Journal XYZ")
        self.assertFalse(result.is_q1)
        self.assertIsNone(result.quartile)
        self.assertEqual(result.method, "not_found")

    def test_is_q1_convenience_wrapper(self):
        self.assertTrue(is_q1(issn="1533-7928"))
        self.assertFalse(is_q1(issn="0000-0000"))

    def test_issn_takes_priority_over_title(self):
        # Valid ISSN for Q1 journal — should use ISSN path even if title provided
        result = validate_journal(issn="1533-7928", title="Some Other Journal")
        self.assertEqual(result.method, "issn")

    def test_sjr_score_returned(self):
        score = get_sjr_score(issn="1533-7928")
        self.assertIsNotNone(score)
        self.assertGreater(score, 0)


# ---------------------------------------------------------------------------
# Paper dataclass tests
# ---------------------------------------------------------------------------

class TestPaperDataclass(unittest.TestCase):

    def test_within_year_range(self):
        p = _make_paper(year=2023)
        self.assertTrue(p.is_within_year_range(2022, 2026))
        self.assertFalse(p.is_within_year_range(2024, 2026))

    def test_year_none_is_not_within_range(self):
        p = _make_paper(year=None)
        self.assertFalse(p.is_within_year_range(2022, 2026))

    def test_to_dict_contains_all_keys(self):
        p = _make_paper()
        d = p.to_dict()
        for key in ["title", "abstract", "authors", "year", "venue",
                    "issn", "doi", "arxiv_id", "pdf_url", "citation_count",
                    "source", "sjr_quartile", "is_q1"]:
            self.assertIn(key, d)


# ---------------------------------------------------------------------------
# Fetcher parsing tests
# ---------------------------------------------------------------------------

class TestSSParsing(unittest.TestCase):

    def test_parse_complete_record(self):
        raw = {
            "title": "Fine-Tuning BERT for Clinical NER",
            "abstract": "We fine-tune BERT...",
            "authors": [{"name": "Alice"}, {"name": "Bob"}],
            "year": 2023,
            "venue": "EMNLP",
            "externalIds": {"DOI": "10.1234/test", "ArXiv": "2301.12345"},
            "citationCount": 42,
            "openAccessPdf": {"url": "https://arxiv.org/pdf/2301.12345.pdf"},
            "publicationVenue": {
                "name": "Empirical Methods in Natural Language Processing",
                "issn": ["1234-5678"],
            },
        }
        paper = _parse_ss_paper(raw)
        self.assertEqual(paper.title, "Fine-Tuning BERT for Clinical NER")
        self.assertEqual(paper.authors, ["Alice", "Bob"])
        self.assertEqual(paper.year, 2023)
        self.assertEqual(paper.doi, "10.1234/test")
        self.assertEqual(paper.arxiv_id, "2301.12345")
        self.assertEqual(paper.citation_count, 42)
        self.assertEqual(paper.issn, "1234-5678")
        self.assertEqual(paper.source, "semantic_scholar")

    def test_parse_minimal_record(self):
        raw = {"title": "Minimal Paper", "year": 2024}
        paper = _parse_ss_paper(raw)
        self.assertEqual(paper.title, "Minimal Paper")
        self.assertIsNone(paper.doi)
        self.assertIsNone(paper.issn)
        self.assertEqual(paper.citation_count, 0)

    def test_parse_null_venue(self):
        raw = {
            "title": "Paper With No Venue",
            "publicationVenue": None,
            "venue": None,
        }
        paper = _parse_ss_paper(raw)
        self.assertIsNone(paper.venue)


# ---------------------------------------------------------------------------
# Deduplication tests
# ---------------------------------------------------------------------------

class TestDeduplication(unittest.TestCase):

    def test_doi_deduplication(self):
        p1 = _make_paper(title="Paper A", doi="10.1234/a", source="semantic_scholar")
        p2 = _make_paper(title="Paper A", doi="10.1234/a", source="arxiv")
        result = _deduplicate([p1, p2])
        self.assertEqual(len(result), 1)
        # SS version should be kept (sorted first)
        self.assertEqual(result[0].source, "semantic_scholar")

    def test_title_deduplication(self):
        p1 = _make_paper(title="Transformers for Medical Imaging", doi=None)
        p2 = _make_paper(title="Transformers for Medical Imaging", doi=None)
        p2.source = "arxiv"
        result = _deduplicate([p1, p2])
        self.assertEqual(len(result), 1)

    def test_different_papers_not_deduplicated(self):
        p1 = _make_paper(title="Paper One", doi="10.1/one")
        p2 = _make_paper(title="Paper Two", doi="10.1/two")
        result = _deduplicate([p1, p2])
        self.assertEqual(len(result), 2)

    def test_title_fingerprint_normalises_case_and_punctuation(self):
        fp1 = _title_fingerprint("Transformers: A Survey")
        fp2 = _title_fingerprint("transformers a survey")
        self.assertEqual(fp1, fp2)


# ---------------------------------------------------------------------------
# Q1 validation pass tests
# ---------------------------------------------------------------------------

class TestValidatePapers(unittest.TestCase):

    def test_q1_paper_gets_flagged(self):
        p = _make_paper(issn="1533-7928")   # JMLR — Q1
        _validate_papers([p])
        self.assertTrue(p.is_q1)
        self.assertEqual(p.sjr_quartile, "Q1")

    def test_unknown_paper_not_q1(self):
        p = _make_paper(issn="0000-9999", year=2023)
        p.venue = "Unknown Conference XYZ"
        _validate_papers([p])
        self.assertFalse(p.is_q1)

    def test_arxiv_paper_flagged_as_preprint(self):
        p = _make_paper(source="arxiv", issn=None)
        p.source = "arxiv"
        p.issn = None
        _validate_papers([p])
        self.assertFalse(p.is_q1)
        self.assertEqual(p.sjr_quartile, "preprint")


# ---------------------------------------------------------------------------
# Agent orchestration tests (mocked HTTP)
# ---------------------------------------------------------------------------

class TestLiteratureAgent(unittest.TestCase):

    def _make_q1_papers(self, n: int) -> list[Paper]:
        papers = []
        for i in range(n):
            p = _make_paper(
                title=f"Q1 Paper {i}",
                doi=f"10.1234/{i}",
                issn="1533-7928",  # JMLR — Q1
                year=2023,
            )
            papers.append(p)
        return papers

    @patch("module1.agent._store_papers")
    @patch("module1.agent.enrich_with_crossref", side_effect=lambda p: p)
    @patch("module1.agent.fetch_from_arxiv")
    @patch("module1.agent.fetch_from_semantic_scholar")
    def test_returns_literature_result(self, mock_ss, mock_arxiv, mock_enrich, mock_store):
        mock_ss.return_value = self._make_q1_papers(15)
        mock_arxiv.return_value = []
        intent = _make_intent()

        from module1.agent import run_literature_search
        result = run_literature_search(intent, pipeline_id="pipe-test", store=True)

        self.assertIsInstance(result, LiteratureResult)
        self.assertGreaterEqual(result.total_q1, MIN_Q1_PAPERS)
        mock_store.assert_called_once()

    @patch("module1.agent._store_papers")
    @patch("module1.agent.enrich_with_crossref", side_effect=lambda p: p)
    @patch("module1.agent.fetch_from_arxiv")
    @patch("module1.agent.fetch_from_semantic_scholar")
    def test_widens_query_when_insufficient_q1(self, mock_ss, mock_arxiv, mock_enrich, mock_store):
        # First call returns too few Q1 papers, second (widened) returns enough
        few_papers = self._make_q1_papers(3)
        many_papers = self._make_q1_papers(15)
        mock_ss.side_effect = [few_papers, many_papers]
        mock_arxiv.return_value = []
        intent = _make_intent()

        from module1.agent import run_literature_search
        result = run_literature_search(intent, store=False)

        self.assertTrue(result.widened)
        self.assertEqual(mock_ss.call_count, 2)

    @patch("module1.agent._store_papers")
    @patch("module1.agent.enrich_with_crossref", side_effect=lambda p: p)
    @patch("module1.agent.fetch_from_arxiv")
    @patch("module1.agent.fetch_from_semantic_scholar")
    def test_arxiv_papers_included_in_total(self, mock_ss, mock_arxiv, mock_enrich, mock_store):
        ss_papers = self._make_q1_papers(12)
        arxiv_paper = _make_paper(title="ArXiv Only Paper", doi=None, issn=None, source="arxiv")
        arxiv_paper.source = "arxiv"
        mock_ss.return_value = ss_papers
        mock_arxiv.return_value = [arxiv_paper]
        intent = _make_intent()

        from module1.agent import run_literature_search
        result = run_literature_search(intent, store=False)

        self.assertEqual(len(result.arxiv_papers), 1)
        self.assertGreater(result.total_fetched, 12)

    @patch("module1.agent._store_papers")
    @patch("module1.agent.enrich_with_crossref", side_effect=lambda p: p)
    @patch("module1.agent.fetch_from_arxiv")
    @patch("module1.agent.fetch_from_semantic_scholar")
    def test_dedup_runs_on_combined_results(self, mock_ss, mock_arxiv, mock_enrich, mock_store):
        # Same paper from both SS and arXiv
        p_ss    = _make_paper(title="Duplicate Paper", doi="10.1/dup", issn="1533-7928")
        p_arxiv = _make_paper(title="Duplicate Paper", doi="10.1/dup", issn=None, source="arxiv")
        p_arxiv.source = "arxiv"
        mock_ss.return_value = [p_ss] + self._make_q1_papers(10)
        mock_arxiv.return_value = [p_arxiv]
        intent = _make_intent()

        from module1.agent import run_literature_search
        result = run_literature_search(intent, store=False)

        # Duplicate should be removed
        dois = [p.doi for p in result.papers if p.doi]
        self.assertEqual(len(dois), len(set(dois)))

    @patch("module1.agent._store_papers")
    @patch("module1.agent.enrich_with_crossref", side_effect=lambda p: p)
    @patch("module1.agent.fetch_from_arxiv")
    @patch("module1.agent.fetch_from_semantic_scholar")
    def test_storage_skipped_when_no_pipeline_id(self, mock_ss, mock_arxiv, mock_enrich, mock_store):
        mock_ss.return_value = self._make_q1_papers(12)
        mock_arxiv.return_value = []
        intent = _make_intent()

        from module1.agent import run_literature_search
        run_literature_search(intent, pipeline_id=None, store=True)

        mock_store.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
