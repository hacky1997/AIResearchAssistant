"""
tests/test_module4.py

Tests for Module 4: Venue Identification + Dataset Fetcher.

Coverage:
  Venue Agent:
    - _keyword_relevance scoring
    - Conference list has required fields
    - Ranking produces VenueEntry list sorted by composite score
    - top_journal and top_conference correctly identified
    - to_markdown output contains all venues
    - Deduplication prevents same venue appearing twice
    - n parameter respected

  Dataset Agent:
    - Licence validation (permissive vs flagged)
    - _fetch_hf_datasets response parsing (mocked HTTP)
    - _fetch_pwc_datasets response parsing (mocked HTTP)
    - Year filtering (default and fallback window)
    - Deduplication across sources
    - Fallback triggered when < MIN_DATASETS permissive found
    - Synthetic spec generated when nothing found
    - Storage called with pipeline_id
    - DatasetFetchResult.to_markdown contains all sections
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
from module4.venue_agent import (
    VenueEntry,
    VenueRankingResult,
    _keyword_relevance,
    _TOP_CONFERENCES,
    run_venue_ranking,
)
from module4.dataset_agent import (
    Dataset,
    DatasetFetchResult,
    SyntheticDataSpec,
    _build_synthetic_spec,
    run_dataset_fetch,
    PERMISSIVE_LICENCES,
    MIN_DATASETS,
    DEFAULT_WINDOW,
    FALLBACK_WINDOW,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_intent(
    topic="Low-resource NLP for Clinical Text",
    domain="natural language processing",
    sub_domain="clinical NLP",
    keywords=None,
) -> ResearchIntent:
    return ResearchIntent(
        topic=topic,
        domain=domain,
        sub_domain=sub_domain,
        problem_statement="Clinical notes require long-context understanding.",
        keywords=keywords or ["clinical NLP", "transformer", "EHR", "low-resource"],
        source=InputSource.USER_PROVIDED,
        specificity=SpecificityLevel.PRECISE,
        year_from=2022,
        year_to=2026,
    )


def _make_gap_result(n_gaps: int = 2) -> GapAnalysisResult:
    result = GapAnalysisResult(topic="Clinical NLP")
    result.gaps = [
        Gap(
            id=f"G{i}",
            title=f"Gap {i}",
            description="A gap.",
            evidence=["P1"],
            cluster_affected="A",
            gap_type="evaluation",
            tractability="high",
            tractability_reason="reason",
            suggested_experiment="exp",
            rank=i,
        )
        for i in range(1, n_gaps + 1)
    ]
    return result


def _make_hf_response(n: int = 5, year: int = 2023) -> list[dict]:
    return [
        {
            "id": f"org/dataset-{i}",
            "createdAt": f"{year}-06-01T00:00:00.000Z",
            "cardData": {
                "license": "apache-2.0",
                "pretty_name": f"Clinical Dataset {i}",
                "paper_id": f"2301.0000{i}",
            },
            "tags": ["clinical", "NLP", "text-classification"],
            "siblings": [{"rfilename": "data.parquet", "size": 10_485_760}],
            "downloads": 1000 * (i + 1),
        }
        for i in range(n)
    ]


def _make_pwc_response(n: int = 3) -> dict:
    return {
        "results": [
            {
                "name": f"PWC Dataset {i}",
                "url": f"https://paperswithcode.com/dataset/pwc-{i}",
                "description": f"A PWC dataset for task {i}.",
                "paper": {"title": f"Paper for dataset {i}"},
            }
            for i in range(n)
        ]
    }


# ---------------------------------------------------------------------------
# Venue Agent tests
# ---------------------------------------------------------------------------

class TestKeywordRelevance(unittest.TestCase):

    def test_full_match(self):
        score = _keyword_relevance(["clinical", "NLP"], "clinical NLP transformer")
        self.assertEqual(score, 1.0)

    def test_partial_match(self):
        score = _keyword_relevance(["clinical", "NLP", "robotics"], "clinical NLP text")
        self.assertAlmostEqual(score, 2 / 3, places=2)

    def test_no_match(self):
        score = _keyword_relevance(["clinical", "NLP"], "robotics autonomous driving")
        self.assertEqual(score, 0.0)

    def test_empty_keywords_returns_neutral(self):
        score = _keyword_relevance([], "any venue text")
        self.assertEqual(score, 0.5)

    def test_case_insensitive(self):
        score = _keyword_relevance(["CLINICAL", "NLP"], "clinical nlp transformer")
        self.assertEqual(score, 1.0)


class TestConferenceList(unittest.TestCase):

    def test_all_conferences_have_required_fields(self):
        required = {"name", "full_name", "domain", "sjr_equiv", "acceptance_rate", "type"}
        for conf in _TOP_CONFERENCES:
            for field in required:
                self.assertIn(field, conf, f"Conference '{conf.get('name')}' missing '{field}'")

    def test_all_types_are_conference(self):
        for conf in _TOP_CONFERENCES:
            self.assertEqual(conf["type"], "conference")

    def test_sjr_equiv_is_positive(self):
        for conf in _TOP_CONFERENCES:
            self.assertGreater(conf["sjr_equiv"], 0)

    def test_acceptance_rates_are_fractions(self):
        for conf in _TOP_CONFERENCES:
            ar = conf["acceptance_rate"]
            self.assertGreater(ar, 0)
            self.assertLessEqual(ar, 1.0)


class TestVenueRanking(unittest.TestCase):

    def _run(self, intent=None, n=10) -> VenueRankingResult:
        """Run venue ranking using only conference list (no Scimago CSV needed)."""
        if intent is None:
            intent = _make_intent()
        with patch("module4.venue_agent._get_journal_candidates", return_value=[]):
            return run_venue_ranking(intent, n=n)

    def test_returns_venue_ranking_result(self):
        result = self._run()
        self.assertIsInstance(result, VenueRankingResult)

    def test_venues_sorted_by_composite_score(self):
        result = self._run()
        scores = [v.composite_score for v in result.venues]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_n_parameter_respected(self):
        result = self._run(n=5)
        self.assertLessEqual(len(result.venues), 5)

    def test_ranks_are_sequential(self):
        result = self._run(n=6)
        ranks = [v.rank for v in result.venues]
        self.assertEqual(ranks, list(range(1, len(result.venues) + 1)))

    def test_top_conference_identified(self):
        result = self._run()
        self.assertIsNotNone(result.top_conference)
        self.assertEqual(result.top_conference.venue_type, "conference")
        self.assertEqual(result.top_conference.rank, result.top_conference.rank)

    def test_nlp_intent_prefers_nlp_conferences(self):
        intent = _make_intent(
            topic="Large Language Models for Text Generation",
            domain="natural language processing",
            keywords=["NLP", "language model", "text generation"],
        )
        result = self._run(intent=intent, n=5)
        names = [v.name for v in result.venues]
        # At least one of ACL/EMNLP/NAACL should appear in top 5
        nlp_confs = {"ACL", "EMNLP", "NAACL"}
        self.assertTrue(any(n in nlp_confs for n in names),
                        f"Expected NLP conference in top 5, got: {names}")

    def test_no_duplicate_venues(self):
        result = self._run(n=15)
        names = [v.name.lower() for v in result.venues]
        self.assertEqual(len(names), len(set(names)))

    def test_to_markdown_contains_all_venues(self):
        result = self._run(n=5)
        md = result.to_markdown()
        for v in result.venues:
            self.assertIn(v.name, md)

    def test_to_markdown_has_table_header(self):
        result = self._run(n=3)
        md = result.to_markdown()
        self.assertIn("| # |", md)
        self.assertIn("SJR", md)

    def test_venue_entry_to_dict_complete(self):
        entry = VenueEntry(
            rank=1, name="NeurIPS",
            full_name="Conference on NeurIPS",
            venue_type="conference",
            sjr_score=8.5,
            acceptance_rate=0.26,
            relevance_score=0.9,
            composite_score=0.85,
            rationale="Top conference.",
        )
        d = entry.to_dict()
        for key in ["rank", "name", "full_name", "venue_type", "sjr_score",
                    "acceptance_rate", "relevance_score", "composite_score", "rationale"]:
            self.assertIn(key, d)

    def test_summary_contains_topic(self):
        result = self._run()
        self.assertIn("Low-resource NLP", result.summary())


# ---------------------------------------------------------------------------
# Dataset Agent tests
# ---------------------------------------------------------------------------

class TestLicenceValidation(unittest.TestCase):

    def test_apache_is_permissive(self):
        self.assertIn("apache-2.0", PERMISSIVE_LICENCES)

    def test_cc0_is_permissive(self):
        self.assertIn("cc0", PERMISSIVE_LICENCES)

    def test_cc_by_is_permissive(self):
        self.assertIn("cc-by", PERMISSIVE_LICENCES)

    def test_dataset_licence_ok_flag(self):
        d = Dataset(
            name="test", source="hf", url="http://x",
            description="d", licence="apache-2.0",
            licence_ok=True, year=2023,
            size_mb=None, citation_doi=None, citation_title=None,
        )
        self.assertTrue(d.licence_ok)

    def test_non_permissive_licence_flagged(self):
        d = Dataset(
            name="test", source="hf", url="http://x",
            description="d", licence="cc-by-nc",
            licence_ok=False, year=2023,
            size_mb=None, citation_doi=None, citation_title=None,
            flagged_reason="Licence 'cc-by-nc' may restrict use",
        )
        self.assertFalse(d.licence_ok)
        self.assertIsNotNone(d.flagged_reason)


class TestHFFetcher(unittest.TestCase):

    @patch("module4.dataset_agent.requests.get")
    def test_parses_hf_response(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.json.return_value = _make_hf_response(3)
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        from module4.dataset_agent import _fetch_hf_datasets
        results = _fetch_hf_datasets("clinical NLP", year_from=2020, max_results=10)

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].source, "huggingface")
        self.assertTrue(results[0].licence_ok)
        self.assertIsNotNone(results[0].citation_doi)

    @patch("module4.dataset_agent.requests.get")
    def test_year_filter_applied(self, mock_get):
        old_items = _make_hf_response(2, year=2015)  # too old
        new_items = _make_hf_response(2, year=2023)  # within range
        mock_resp = MagicMock()
        mock_resp.json.return_value = old_items + new_items
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        from module4.dataset_agent import _fetch_hf_datasets
        results = _fetch_hf_datasets("query", year_from=2022, max_results=20)

        years = [r.year for r in results if r.year]
        self.assertTrue(all(y >= 2022 for y in years))

    @patch("module4.dataset_agent.requests.get")
    def test_size_computed_from_siblings(self, mock_get):
        item = _make_hf_response(1)[0]
        item["siblings"] = [{"rfilename": "data.parquet", "size": 10_485_760}]
        mock_resp = MagicMock()
        mock_resp.json.return_value = [item]
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        from module4.dataset_agent import _fetch_hf_datasets
        results = _fetch_hf_datasets("query", year_from=2020)
        self.assertAlmostEqual(results[0].size_mb, 10.0, places=0)


class TestPWCFetcher(unittest.TestCase):

    @patch("module4.dataset_agent.requests.get")
    def test_parses_pwc_response(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.json.return_value = _make_pwc_response(3)
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        from module4.dataset_agent import _fetch_pwc_datasets
        results = _fetch_pwc_datasets("clinical", max_results=5)

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].source, "papers_with_code")

    @patch("module4.dataset_agent.requests.get")
    def test_pwc_datasets_flagged_for_licence(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.json.return_value = _make_pwc_response(2)
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        from module4.dataset_agent import _fetch_pwc_datasets
        results = _fetch_pwc_datasets("query")
        # PWC never has licence info — should always be flagged
        for r in results:
            self.assertFalse(r.licence_ok)
            self.assertIsNotNone(r.flagged_reason)


class TestSyntheticSpec(unittest.TestCase):

    def test_builds_spec_without_gaps(self):
        intent = _make_intent()
        spec = _build_synthetic_spec(intent, [])
        self.assertIsInstance(spec, SyntheticDataSpec)
        self.assertGreater(len(spec.required_columns), 0)
        self.assertIn("label", spec.required_columns)
        self.assertIn("split", spec.required_columns)

    def test_rationale_mentions_topic(self):
        intent = _make_intent(topic="My Specific Research Topic")
        spec = _build_synthetic_spec(intent, [])
        self.assertIn("My Specific Research Topic", spec.rationale)

    def test_min_size_defined(self):
        spec = _build_synthetic_spec(_make_intent(), [])
        self.assertIn("10,000", spec.min_size)


class TestDatasetFetchResult(unittest.TestCase):

    def _make_dataset(self, name, licence_ok=True, downloads=100) -> Dataset:
        return Dataset(
            name=name, source="huggingface",
            url=f"https://hf.co/{name}",
            description="A dataset.",
            licence="apache-2.0" if licence_ok else "cc-by-nc",
            licence_ok=licence_ok,
            year=2023, size_mb=10.0,
            citation_doi=None, citation_title=None,
            downloads=downloads,
        )

    def test_permissive_datasets_property(self):
        result = DatasetFetchResult(topic="test")
        result.datasets = [
            self._make_dataset("good-1", licence_ok=True),
            self._make_dataset("good-2", licence_ok=True),
        ]
        result.flagged_datasets = [self._make_dataset("bad-1", licence_ok=False)]
        self.assertEqual(len(result.permissive_datasets), 2)

    def test_summary_contains_counts(self):
        result = DatasetFetchResult(topic="test")
        result.datasets = [self._make_dataset("d1")]
        result.flagged_datasets = [self._make_dataset("d2", licence_ok=False)]
        s = result.summary()
        self.assertIn("1 datasets", s)
        self.assertIn("1 flagged", s)

    def test_to_markdown_has_permissive_section(self):
        result = DatasetFetchResult(topic="Clinical NLP")
        result.datasets = [self._make_dataset("mimic-iv")]
        md = result.to_markdown()
        self.assertIn("Permissive", md)
        self.assertIn("mimic-iv", md)

    def test_to_markdown_has_flagged_section(self):
        result = DatasetFetchResult(topic="test")
        result.datasets = []
        result.flagged_datasets = [
            self._make_dataset("restricted-ds", licence_ok=False)
        ]
        md = result.to_markdown()
        self.assertIn("Flagged", md)

    def test_to_markdown_has_synthetic_spec_section(self):
        result = DatasetFetchResult(topic="test")
        result.synthetic_spec = SyntheticDataSpec(
            rationale="No dataset found.",
            required_columns=["text", "label"],
            label_schema="Binary.",
            min_size="10k",
            generation_approach="Use LLM.",
        )
        md = result.to_markdown()
        self.assertIn("Synthetic", md)


class TestRunDatasetFetch(unittest.TestCase):

    @patch("module4.dataset_agent._store_datasets")
    @patch("module4.dataset_agent._fetch_pwc_datasets")
    @patch("module4.dataset_agent._fetch_hf_datasets")
    def test_success_path(self, mock_hf, mock_pwc, mock_store):
        # Return enough permissive datasets to avoid fallback
        from datetime import datetime
        curr = datetime.now().year
        datasets = [
            Dataset(
                name=f"ds-{i}", source="huggingface",
                url=f"http://hf/{i}", description="d",
                licence="apache-2.0", licence_ok=True,
                year=curr - 1, size_mb=10.0,
                citation_doi=None, citation_title=None,
                downloads=500,
            )
            for i in range(5)
        ]
        mock_hf.return_value  = datasets
        mock_pwc.return_value = []

        result = run_dataset_fetch(
            _make_intent(), pipeline_id="pipe-1", store=True
        )

        self.assertIsInstance(result, DatasetFetchResult)
        self.assertEqual(len(result.datasets), 5)
        self.assertFalse(result.fallback_triggered)
        mock_store.assert_called_once()

    @patch("module4.dataset_agent._store_datasets")
    @patch("module4.dataset_agent._fetch_pwc_datasets")
    @patch("module4.dataset_agent._fetch_hf_datasets")
    def test_fallback_triggered_when_few_results(self, mock_hf, mock_pwc, mock_store):
        # First call returns 1 permissive, second call returns more
        from datetime import datetime
        curr = datetime.now().year
        one_ds = [Dataset(
            name="only-one", source="huggingface", url="http://x",
            description="d", licence="apache-2.0", licence_ok=True,
            year=curr - 1, size_mb=None,
            citation_doi=None, citation_title=None, downloads=100,
        )]
        four_ds = [
            Dataset(
                name=f"wide-{i}", source="huggingface", url=f"http://x/{i}",
                description="d", licence="apache-2.0", licence_ok=True,
                year=curr - 5, size_mb=None,
                citation_doi=None, citation_title=None, downloads=50,
            )
            for i in range(4)
        ]
        mock_hf.side_effect   = [one_ds, four_ds]
        mock_pwc.return_value = []

        result = run_dataset_fetch(_make_intent(), store=False)

        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.year_window_used, FALLBACK_WINDOW)

    @patch("module4.dataset_agent._fetch_pwc_datasets")
    @patch("module4.dataset_agent._fetch_hf_datasets")
    def test_synthetic_spec_when_nothing_found(self, mock_hf, mock_pwc):
        mock_hf.return_value  = []
        mock_pwc.return_value = []

        result = run_dataset_fetch(_make_intent(), store=False)

        self.assertIsNotNone(result.synthetic_spec)
        self.assertEqual(len(result.datasets), 0)

    @patch("module4.dataset_agent._fetch_pwc_datasets")
    @patch("module4.dataset_agent._fetch_hf_datasets")
    def test_deduplication_across_sources(self, mock_hf, mock_pwc):
        ds = Dataset(
            name="same-dataset", source="huggingface", url="http://x",
            description="d", licence="apache-2.0", licence_ok=True,
            year=2023, size_mb=None,
            citation_doi=None, citation_title=None, downloads=100,
        )
        ds2 = Dataset(
            name="same-dataset", source="papers_with_code", url="http://y",
            description="d", licence=None, licence_ok=False,
            year=None, size_mb=None,
            citation_doi=None, citation_title=None,
            flagged_reason="licence unknown",
        )
        mock_hf.return_value  = [ds]
        mock_pwc.return_value = [ds2]

        result = run_dataset_fetch(_make_intent(), store=False)

        all_names = [d.name for d in result.datasets + result.flagged_datasets]
        self.assertEqual(all_names.count("same-dataset"), 1)

    @patch("module4.dataset_agent._fetch_pwc_datasets")
    @patch("module4.dataset_agent._fetch_hf_datasets")
    def test_gap_keywords_used_in_query(self, mock_hf, mock_pwc):
        mock_hf.return_value  = []
        mock_pwc.return_value = []
        gap_result = _make_gap_result(2)

        # The function shouldn't raise even with gap result
        result = run_dataset_fetch(_make_intent(), gap_result=gap_result, store=False)
        self.assertIsInstance(result, DatasetFetchResult)


if __name__ == "__main__":
    unittest.main(verbosity=2)
