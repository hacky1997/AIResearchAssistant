"""
tests/test_module3.py

Tests for Module 3: Gap & Limitation Analysis Agent.

Coverage:
  - Prompt generation (required fields, anti-platitude rules)
  - Gap validation (_validate_gaps — no evidence, bad IDs, dedup, max cap)
  - _prepare_paper_inputs (correct ID assignment, summary merging)
  - GapAnalysisResult helpers (top_gaps, summary_report)
  - Gap.to_dict (complete shape)
  - run_gap_analysis — full pipeline with mocked LLM:
      * success path (3 steps complete)
      * no Q1 papers early exit
      * selection failure
      * extraction failure
      * ranking failure graceful degradation
      * gap validation filters zero-evidence gaps
  - Markdown report renderer
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import InputSource, ResearchIntent, SpecificityLevel
from module1.agent import LiteratureResult
from module1.fetcher import Paper
from module2.agent import PaperSummary, SummarisationResult
from module3.agent import (
    Gap,
    GapAnalysisResult,
    _prepare_paper_inputs,
    _validate_gaps,
    run_gap_analysis,
)
from module3.prompts import (
    gap_extraction_prompt,
    gap_ranking_prompt,
    gap_report_md_template,
    paper_selection_rationale_prompt,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_intent(topic="Efficient Transformers for Clinical NLP") -> ResearchIntent:
    return ResearchIntent(
        topic=topic,
        domain="natural language processing",
        sub_domain="clinical NLP",
        problem_statement="Clinical notes require long-context understanding.",
        keywords=["transformers", "clinical NLP", "long-context"],
        source=InputSource.USER_PROVIDED,
        specificity=SpecificityLevel.PRECISE,
        year_from=2022, year_to=2026,
    )


def _make_paper(title="Paper A", doi="10.1/a", year=2023, is_q1=True) -> Paper:
    p = Paper(
        title=title,
        abstract=(
            f"We propose a new method for {title}. "
            "Our approach reduces complexity from O(n^2) to O(n log n). "
            "We evaluate on the MIMIC-III dataset (50k clinical notes). "
            "Achieves 5% improvement over baseline. "
            "Limitation: only evaluated on English clinical notes. "
            "We use the MIMIC-III benchmark for all experiments."
        ),
        authors=["Author One", "Author Two"],
        year=year,
        venue="Journal of Machine Learning Research",
        issn="1533-7928",
        doi=doi,
        arxiv_id=None,
        pdf_url=None,
        citation_count=50,
        source="semantic_scholar",
    )
    p.is_q1 = is_q1
    p.sjr_quartile = "Q1" if is_q1 else None
    return p


def _make_paper_summary(paper: Paper, idx: int = 0) -> PaperSummary:
    return PaperSummary(
        paper=paper,
        one_liner=f"One liner for {paper.title}.",
        mechanism="The mechanism involves sparse attention patterns.",
        improvement="5% improvement over baseline on MIMIC-III.",
        datasets="MIMIC-III (50k clinical notes).",
        limitation="Only evaluated on English clinical notes.",
        keywords=["sparse attention", "clinical NLP"],
        why_matters="Important baseline for clinical NLP.",
        markdown=f"# {paper.title}\n\ncontent\n",
    )


def _make_literature(n_papers: int = 4) -> LiteratureResult:
    intent = _make_intent()
    result = LiteratureResult(intent=intent)
    papers = [_make_paper(title=f"Paper {i}", doi=f"10.1/{i}") for i in range(n_papers)]
    result.papers       = papers
    result.q1_papers    = papers
    result.arxiv_papers = []
    result.total_fetched = n_papers
    result.total_q1      = n_papers
    return result


def _make_summarisation(literature: LiteratureResult) -> SummarisationResult:
    result = SummarisationResult()
    result.summaries = [
        _make_paper_summary(p, i)
        for i, p in enumerate(literature.q1_papers)
    ]
    result.total_processed = len(result.summaries)
    return result


def _mock_selection_response(n_papers: int = 4) -> dict:
    return {
        "included": [
            {
                "id": f"P{i+1}",
                "title": f"Paper {i}",
                "reason": f"Directly addresses clinical NLP efficiency.",
                "cluster": "attention-based methods" if i < 2 else "graph approaches",
            }
            for i in range(n_papers)
        ],
        "excluded": [],
    }


def _mock_gap_extraction_response() -> dict:
    return {
        "gaps": [
            {
                "id": "G1",
                "title": "No multilingual evaluation",
                "description": "All papers evaluate on English-only clinical notes. "
                               "Performance on non-English EHR data is unknown.",
                "evidence": ["P1", "P2"],
                "cluster_affected": "attention-based methods",
                "gap_type": "evaluation",
                "tractability": "high",
                "tractability_reason": "Multilingual datasets exist (e.g. eICU, CLEF).",
                "suggested_experiment": "Fine-tune best model on French/Spanish EHR data "
                                        "and compare against English performance.",
            },
            {
                "id": "G2",
                "title": "Missing reproducibility baselines",
                "description": "No paper provides code or reproducible training scripts. "
                               "Results cannot be independently verified.",
                "evidence": ["P3", "P4"],
                "cluster_affected": "graph approaches",
                "gap_type": "reproducibility",
                "tractability": "medium",
                "tractability_reason": "Requires reimplementation effort.",
                "suggested_experiment": "Reimplement top method and release code with "
                                        "full hyperparameter documentation.",
            },
        ]
    }


def _mock_ranking_response() -> dict:
    return {
        "ranked_gaps": [
            {
                "rank": 1,
                "gap_id": "G1",
                "priority_score": 0.87,
                "priority_reason": "Multilingual evaluation is tractable and would have "
                                   "immediate practical impact in clinical NLP.",
            },
            {
                "rank": 2,
                "gap_id": "G2",
                "priority_score": 0.64,
                "priority_reason": "Reproducibility is important but less novel.",
            },
        ],
        "recommended_focus": "Address the multilingual evaluation gap by extending "
                             "the top attention-based method to French and Spanish EHR data. "
                             "This requires minimal new method development and would "
                             "produce a strong applied contribution.",
    }


def _make_mock_llm(responses: list[dict]):
    """Returns a mock LLM callable that returns responses in order."""
    call_count = [0]

    def mock_llm(system: str, user: str) -> dict:
        idx = call_count[0]
        call_count[0] += 1
        return responses[idx % len(responses)]

    return mock_llm


# ---------------------------------------------------------------------------
# Prompt tests
# ---------------------------------------------------------------------------

class TestPrompts(unittest.TestCase):

    def test_selection_prompt_contains_include_exclude(self):
        prompt = paper_selection_rationale_prompt(
            "test topic",
            [{"title": "Paper A", "abstract": "An abstract."}],
        )
        self.assertIn("INCLUDE", prompt)
        self.assertIn("EXCLUDE", prompt)
        self.assertIn("cluster", prompt)

    def test_selection_prompt_contains_paper_titles(self):
        prompt = paper_selection_rationale_prompt(
            "topic",
            [{"title": "My Special Paper", "abstract": "abstract"}],
        )
        self.assertIn("My Special Paper", prompt)

    def test_gap_extraction_prompt_forbids_platitudes(self):
        prompt = gap_extraction_prompt(
            "topic",
            {"cluster A": ["P1"]},
            [{"id": "P1", "title": "T", "improvement": "i",
              "limitation": "l", "datasets": "d"}],
        )
        self.assertIn("more research is needed", prompt)   # listed as forbidden
        self.assertIn("specific", prompt)

    def test_gap_extraction_prompt_requires_evidence_field(self):
        prompt = gap_extraction_prompt("topic", {}, [])
        self.assertIn("evidence", prompt)

    def test_ranking_prompt_contains_gap_json(self):
        gaps = json.dumps([{"id": "G1", "title": "A gap"}])
        prompt = gap_ranking_prompt(gaps, "topic")
        self.assertIn("G1", prompt)
        self.assertIn("tractable", prompt)

    def test_ranking_prompt_requires_recommended_focus(self):
        prompt = gap_ranking_prompt("[]", "topic")
        self.assertIn("recommended_focus", prompt)


# ---------------------------------------------------------------------------
# Gap validation tests
# ---------------------------------------------------------------------------

class TestValidateGaps(unittest.TestCase):

    def _make_raw_gap(self, gid="G1", title="A gap", evidence=None) -> dict:
        return {
            "id": gid,
            "title": title,
            "description": "A description.",
            "evidence": evidence if evidence is not None else ["P1"],
            "cluster_affected": "cluster A",
            "gap_type": "evaluation",
            "tractability": "high",
            "tractability_reason": "reason",
            "suggested_experiment": "experiment",
        }

    def test_gap_with_no_evidence_rejected(self):
        gap = self._make_raw_gap(evidence=[])
        result = _validate_gaps([gap], valid_paper_ids={"P1", "P2"})
        self.assertEqual(result, [])

    def test_gap_with_invalid_paper_id_evidence_rejected(self):
        gap = self._make_raw_gap(evidence=["P99"])
        result = _validate_gaps([gap], valid_paper_ids={"P1", "P2"})
        self.assertEqual(result, [])

    def test_gap_with_mixed_evidence_keeps_valid_ids(self):
        gap = self._make_raw_gap(evidence=["P1", "P99"])
        result = _validate_gaps([gap], valid_paper_ids={"P1", "P2"})
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["evidence"], ["P1"])

    def test_duplicate_titles_deduplicated(self):
        g1 = self._make_raw_gap(gid="G1", title="Same gap title", evidence=["P1"])
        g2 = self._make_raw_gap(gid="G2", title="Same gap title", evidence=["P2"])
        result = _validate_gaps([g1, g2], valid_paper_ids={"P1", "P2"})
        self.assertEqual(len(result), 1)

    def test_max_gaps_enforced(self):
        gaps = [
            self._make_raw_gap(gid=f"G{i}", title=f"Gap {i}", evidence=["P1"])
            for i in range(20)
        ]
        from module3.agent import MAX_GAPS
        result = _validate_gaps(gaps, valid_paper_ids={"P1"})
        self.assertEqual(len(result), MAX_GAPS)

    def test_valid_gap_passes_through(self):
        gap = self._make_raw_gap(evidence=["P1", "P2"])
        result = _validate_gaps([gap], valid_paper_ids={"P1", "P2"})
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["id"], "G1")


# ---------------------------------------------------------------------------
# _prepare_paper_inputs tests
# ---------------------------------------------------------------------------

class TestPreparePaperInputs(unittest.TestCase):

    def test_assigns_sequential_ids(self):
        lit   = _make_literature(3)
        summ  = _make_summarisation(lit)
        sel, _ = _prepare_paper_inputs(lit, summ)
        ids = [p["id"] for p in sel]
        self.assertEqual(ids, ["P1", "P2", "P3"])

    def test_abstracts_included_for_selection(self):
        lit  = _make_literature(2)
        summ = _make_summarisation(lit)
        sel, _ = _prepare_paper_inputs(lit, summ)
        for p in sel:
            self.assertIn("abstract", p)
            self.assertGreater(len(p["abstract"]), 0)

    def test_summaries_merged_correctly(self):
        lit  = _make_literature(2)
        summ = _make_summarisation(lit)
        _, gaps_input = _prepare_paper_inputs(lit, summ)
        for s in gaps_input:
            self.assertIn("limitation", s)
            self.assertIn("improvement", s)
            self.assertIn("datasets", s)

    def test_missing_summary_gives_empty_fields(self):
        lit  = _make_literature(2)
        # Empty summarisation — no summaries
        summ = SummarisationResult()
        _, gaps_input = _prepare_paper_inputs(lit, summ)
        for s in gaps_input:
            self.assertEqual(s["limitation"], "")


# ---------------------------------------------------------------------------
# Gap and GapAnalysisResult tests
# ---------------------------------------------------------------------------

class TestGapDataclasses(unittest.TestCase):

    def _make_gap(self, rank=1, score=0.9) -> Gap:
        return Gap(
            id="G1",
            title="Multilingual evaluation gap",
            description="No multilingual evaluation.",
            evidence=["P1", "P2"],
            cluster_affected="attention-based",
            gap_type="evaluation",
            tractability="high",
            tractability_reason="Datasets exist.",
            suggested_experiment="Evaluate on French EHR.",
            rank=rank,
            priority_score=score,
            priority_reason="High impact.",
        )

    def test_to_dict_complete(self):
        d = self._make_gap().to_dict()
        for key in ["id", "title", "description", "evidence",
                    "cluster_affected", "gap_type", "tractability",
                    "tractability_reason", "suggested_experiment",
                    "rank", "priority_score", "priority_reason"]:
            self.assertIn(key, d)

    def test_top_gaps_returns_sorted(self):
        result = GapAnalysisResult(topic="test")
        result.gaps = [
            self._make_gap(rank=3),
            self._make_gap(rank=1),
            self._make_gap(rank=2),
        ]
        top = result.top_gaps(2)
        self.assertEqual(top[0].rank, 1)
        self.assertEqual(top[1].rank, 2)

    def test_summary_report_format(self):
        result = GapAnalysisResult(topic="test")
        result.gaps = [self._make_gap()]
        result.included_papers = [{"id": "P1"}]
        result.excluded_papers = []
        result.clusters = {"cluster A": ["P1"]}
        s = result.summary_report()
        self.assertIn("1 gaps", s)
        self.assertIn("1 papers included", s)


# ---------------------------------------------------------------------------
# Markdown renderer tests
# ---------------------------------------------------------------------------

class TestMarkdownRenderer(unittest.TestCase):

    def _render(self) -> str:
        gaps = [
            {
                "id": "G1",
                "title": "Multilingual gap",
                "description": "No multilingual evaluation.",
                "evidence": ["P1"],
                "cluster_affected": "cluster A",
                "gap_type": "evaluation",
                "tractability": "high",
                "tractability_reason": "Datasets exist.",
                "suggested_experiment": "Evaluate on French EHR.",
                "rank": 1,
                "priority_score": 0.87,
                "priority_reason": "High impact.",
            }
        ]
        ranked = [{"rank": 1, "gap_id": "G1",
                   "priority_score": 0.87, "priority_reason": "High impact."}]
        return gap_report_md_template(
            topic="Clinical NLP",
            gaps=gaps,
            ranked=ranked,
            recommended_focus="Focus on multilingual evaluation.",
            included_papers=[{"id": "P1", "title": "Paper A", "reason": "Relevant."}],
            excluded_papers=[{"id": "P2", "title": "Paper B", "reason": "Tangential."}],
        )

    def test_topic_in_header(self):
        self.assertIn("Clinical NLP", self._render())

    def test_recommended_focus_present(self):
        self.assertIn("Focus on multilingual evaluation", self._render())

    def test_gap_title_present(self):
        self.assertIn("Multilingual gap", self._render())

    def test_gap_type_and_tractability_shown(self):
        md = self._render()
        self.assertIn("evaluation", md)
        self.assertIn("high", md)

    def test_included_and_excluded_papers_listed(self):
        md = self._render()
        self.assertIn("Paper A", md)
        self.assertIn("Paper B", md)

    def test_evidence_paper_ids_shown(self):
        self.assertIn("P1", self._render())


# ---------------------------------------------------------------------------
# run_gap_analysis integration tests
# ---------------------------------------------------------------------------

class TestRunGapAnalysis(unittest.TestCase):

    def _run(self, llm_responses, n_papers=4, store=False):
        lit   = _make_literature(n_papers)
        summ  = _make_summarisation(lit)
        mock_llm = _make_mock_llm(llm_responses)

        with patch("module3.agent._get_llm_caller", return_value=mock_llm), \
             patch("module3.agent._store_gap_analysis") as mock_store:
            result = run_gap_analysis(
                literature=lit,
                summarisation=summ,
                openai_api_key="sk-test",
                store=store,
            )
            return result, mock_store

    def test_full_success_path(self):
        responses = [
            _mock_selection_response(4),
            _mock_gap_extraction_response(),
            _mock_ranking_response(),
        ]
        result, _ = self._run(responses)
        self.assertIsNone(result.error)
        self.assertEqual(len(result.gaps), 2)
        self.assertEqual(result.gaps[0].rank, 1)
        self.assertIn("multilingual", result.recommended_focus.lower())

    def test_gaps_sorted_by_rank(self):
        responses = [
            _mock_selection_response(4),
            _mock_gap_extraction_response(),
            _mock_ranking_response(),
        ]
        result, _ = self._run(responses)
        ranks = [g.rank for g in result.gaps]
        self.assertEqual(ranks, sorted(ranks))

    def test_no_q1_papers_returns_error(self):
        lit  = _make_literature(0)
        lit.q1_papers = []
        summ = _make_summarisation(lit)
        with patch("module3.agent._get_llm_caller"):
            result = run_gap_analysis(lit, summ, openai_api_key="sk-test", store=False)
        self.assertEqual(result.error, "no_q1_papers")

    def test_selection_failure_returns_error(self):
        responses = [None]  # LLM returns None
        result, _ = self._run(responses)
        self.assertEqual(result.error, "selection_rationale_failed")

    def test_extraction_failure_returns_error(self):
        responses = [
            _mock_selection_response(4),
            None,   # extraction fails
        ]
        result, _ = self._run(responses)
        self.assertEqual(result.error, "gap_extraction_failed")

    def test_ranking_failure_uses_unranked_gaps(self):
        responses = [
            _mock_selection_response(4),
            _mock_gap_extraction_response(),
            None,   # ranking fails
        ]
        result, _ = self._run(responses)
        # Should still have gaps — just unranked
        self.assertIsNone(result.error)
        self.assertGreater(len(result.gaps), 0)
        self.assertIn("unavailable", result.recommended_focus.lower())

    def test_zero_evidence_gaps_filtered(self):
        gap_response = {
            "gaps": [
                {
                    "id": "G1",
                    "title": "Gap with no evidence",
                    "description": "desc",
                    "evidence": [],       # no evidence — should be rejected
                    "cluster_affected": "A",
                    "gap_type": "evaluation",
                    "tractability": "high",
                    "tractability_reason": "r",
                    "suggested_experiment": "exp",
                },
                {
                    "id": "G2",
                    "title": "Valid gap",
                    "description": "desc",
                    "evidence": ["P1"],   # valid
                    "cluster_affected": "A",
                    "gap_type": "method",
                    "tractability": "medium",
                    "tractability_reason": "r",
                    "suggested_experiment": "exp",
                },
            ]
        }
        ranking = {
            "ranked_gaps": [
                {"rank": 1, "gap_id": "G2",
                 "priority_score": 0.5, "priority_reason": "r"}
            ],
            "recommended_focus": "Focus on G2.",
        }
        responses = [_mock_selection_response(4), gap_response, ranking]
        result, _ = self._run(responses)
        gap_ids = [g.id for g in result.gaps]
        self.assertNotIn("G1", gap_ids)
        self.assertIn("G2", gap_ids)

    def test_storage_called_with_pipeline_id(self):
        responses = [
            _mock_selection_response(4),
            _mock_gap_extraction_response(),
            _mock_ranking_response(),
        ]
        lit  = _make_literature(4)
        summ = _make_summarisation(lit)
        mock_llm = _make_mock_llm(responses)

        with patch("module3.agent._get_llm_caller", return_value=mock_llm), \
             patch("module3.agent._store_gap_analysis") as mock_store:
            run_gap_analysis(
                lit, summ,
                openai_api_key="sk-test",
                pipeline_id="pipe-abc",
                store=True,
            )
        mock_store.assert_called_once()
        args = mock_store.call_args[0]
        self.assertEqual(args[0], "pipe-abc")

    def test_report_md_generated(self):
        responses = [
            _mock_selection_response(4),
            _mock_gap_extraction_response(),
            _mock_ranking_response(),
        ]
        result, _ = self._run(responses)
        self.assertIn("Gap & Limitation Analysis", result.report_md)
        self.assertGreater(len(result.report_md), 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
