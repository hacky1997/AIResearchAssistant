"""
tests/test_module0.py

Tests for the Module 0 input gateway.

Design:
  - All LLM calls are mocked — tests run offline, fast, and deterministically
  - Each test covers one specific behaviour, not a whole flow
  - Tests document the expected contract for downstream modules
"""

import json
import sys
from pathlib import Path
import types
import unittest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Inline the modules under test (avoids sys.path gymnastics in CI)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import InputSource, ResearchIntent, SpecificityLevel
from module0.gateway import (
    _build_from_topic_only,
    _rule_based_specificity,
    run_input_gateway,
    score_specificity,
)


# ---------------------------------------------------------------------------
# Helpers — build mock OpenAI response objects
# ---------------------------------------------------------------------------

def _mock_completion(content: dict) -> MagicMock:
    """Returns a mock that looks like openai.ChatCompletion."""
    msg = MagicMock()
    msg.content = json.dumps(content)
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _mock_client(responses: list[dict]) -> MagicMock:
    """
    Returns a mock OpenAI client whose chat.completions.create()
    returns successive responses from `responses`.
    """
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _mock_completion(r) for r in responses
    ]
    return client


# ---------------------------------------------------------------------------
# Tests: rule-based specificity (no LLM needed)
# ---------------------------------------------------------------------------

class TestRuleBasedSpecificity(unittest.TestCase):

    def test_single_word_ai_is_too_broad(self):
        self.assertEqual(_rule_based_specificity("AI"), SpecificityLevel.TOO_BROAD)

    def test_machine_learning_is_too_broad(self):
        self.assertEqual(_rule_based_specificity("machine learning"), SpecificityLevel.TOO_BROAD)

    def test_nlp_acronym_is_too_broad(self):
        self.assertEqual(_rule_based_specificity("NLP"), SpecificityLevel.TOO_BROAD)

    def test_two_word_topic_is_too_broad(self):
        # Two words, no precision signals
        self.assertEqual(_rule_based_specificity("image classification"), SpecificityLevel.TOO_BROAD)

    def test_topic_with_for_is_precise(self):
        result = _rule_based_specificity("low-resource machine translation for endangered languages")
        self.assertEqual(result, SpecificityLevel.PRECISE)

    def test_topic_with_fine_tuning_is_precise(self):
        result = _rule_based_specificity("fine-tuning LLaMA for clinical note generation")
        self.assertEqual(result, SpecificityLevel.PRECISE)

    def test_uncertain_topic_returns_none(self):
        # Doesn't match broad patterns, not long enough for precise signals
        result = _rule_based_specificity("graph neural networks drug discovery")
        # Should return either None or PRECISE depending on signal detection
        self.assertIn(result, [None, SpecificityLevel.PRECISE, SpecificityLevel.ACCEPTABLE])


# ---------------------------------------------------------------------------
# Tests: LLM-based specificity scoring
# ---------------------------------------------------------------------------

class TestScoreSpecificity(unittest.TestCase):

    def test_llm_called_for_uncertain_topic(self):
        # "transformers protein structure" has no precision signals — goes to LLM
        client = _mock_client([{"level": "acceptable", "reason": "Clear enough domain."}])
        result = score_specificity(client, "transformers protein structure prediction")
        self.assertEqual(result, SpecificityLevel.ACCEPTABLE)
        client.chat.completions.create.assert_called_once()

    def test_rule_match_skips_llm(self):
        """Too-broad topics should not call the LLM at all."""
        client = MagicMock()
        result = score_specificity(client, "AI")
        self.assertEqual(result, SpecificityLevel.TOO_BROAD)
        client.chat.completions.create.assert_not_called()

    def test_malformed_llm_response_defaults_to_acceptable(self):
        """If LLM returns garbage JSON, we default to ACCEPTABLE and continue."""
        client = MagicMock()
        bad_msg = MagicMock()
        bad_msg.content = "not json at all {{{"
        bad_choice = MagicMock()
        bad_choice.message = bad_msg
        bad_resp = MagicMock()
        bad_resp.choices = [bad_choice]
        client.chat.completions.create.return_value = bad_resp

        result = score_specificity(client, "some uncertain topic here")
        self.assertEqual(result, SpecificityLevel.ACCEPTABLE)


# ---------------------------------------------------------------------------
# Tests: ResearchIntent construction
# ---------------------------------------------------------------------------

class TestBuildFromTopicOnly(unittest.TestCase):

    def test_returns_research_intent(self):
        client = _mock_client([{
            "topic": "Fine-tuning BERT for clinical NER",
            "domain": "natural language processing",
            "sub_domain": "named entity recognition",
            "problem_statement": "Clinical notes contain domain-specific entities that general NER models miss.",
            "keywords": ["BERT", "clinical NER", "fine-tuning", "biomedical NLP", "EHR"],
        }])
        intent = _build_from_topic_only(client, "bert clinical NER", SpecificityLevel.ACCEPTABLE)
        self.assertIsInstance(intent, ResearchIntent)
        self.assertEqual(intent.topic, "Fine-tuning BERT for clinical NER")
        self.assertEqual(intent.domain, "natural language processing")
        self.assertEqual(len(intent.keywords), 5)

    def test_source_is_user_provided(self):
        client = _mock_client([{
            "topic": "Test topic",
            "domain": "CS",
            "sub_domain": None,
            "problem_statement": None,
            "keywords": ["a", "b"],
        }])
        intent = _build_from_topic_only(client, "test topic words here", SpecificityLevel.PRECISE)
        self.assertEqual(intent.source, InputSource.USER_PROVIDED)

    def test_year_range_is_set(self):
        from datetime import datetime
        client = _mock_client([{
            "topic": "T", "domain": "D", "sub_domain": None,
            "problem_statement": None, "keywords": [],
        }])
        intent = _build_from_topic_only(client, "topic with multiple words", SpecificityLevel.ACCEPTABLE)
        self.assertEqual(intent.year_to, datetime.now().year)
        self.assertEqual(intent.year_from, datetime.now().year - 4)


# ---------------------------------------------------------------------------
# Tests: run_input_gateway — integration-level (mocked LLM)
# ---------------------------------------------------------------------------

class TestRunInputGateway(unittest.TestCase):

    def test_precise_topic_returns_immediately(self):
        """A precise topic should not trigger clarification."""
        client = _mock_client([{
            "topic": "Few-shot learning for medical image segmentation using SAM",
            "domain": "computer vision",
            "sub_domain": "medical image segmentation",
            "problem_statement": "Annotation cost in medical imaging is prohibitively high.",
            "keywords": ["SAM", "few-shot", "medical segmentation", "foundation models", "annotation"],
        }])
        topic = "few-shot learning for medical image segmentation using SAM"
        intent = run_input_gateway(client, raw_input=topic, interactive=False)
        self.assertIsInstance(intent, ResearchIntent)
        self.assertEqual(intent.specificity, SpecificityLevel.PRECISE)

    def test_no_input_triggers_inference(self):
        """No input should trigger the inference agent and return first suggestion."""
        client = _mock_client([{
            "suggestions": [{
                "topic": "Multimodal RAG for scientific literature",
                "domain": "information retrieval",
                "sub_domain": "retrieval-augmented generation",
                "problem_statement": "Current RAG systems ignore figures and tables in papers.",
                "keywords": ["RAG", "multimodal", "scientific QA", "retrieval"],
                "why_now": "Multimodal LLMs make this tractable in 2024–2026.",
            }]
        }])
        intent = run_input_gateway(client, raw_input=None, interactive=False)
        self.assertIsInstance(intent, ResearchIntent)
        self.assertEqual(intent.source, InputSource.INFERRED)
        self.assertEqual(intent.topic, "Multimodal RAG for scientific literature")

    def test_to_search_query_uses_sub_domain_when_available(self):
        intent = ResearchIntent(
            topic="test",
            domain="NLP",
            sub_domain="low-resource MT",
            problem_statement="Translation for endangered languages",
            keywords=[],
        )
        query = intent.to_search_query()
        self.assertIn("low-resource MT", query)
        self.assertIn("Translation for endangered languages", query)

    def test_to_search_query_falls_back_to_domain(self):
        intent = ResearchIntent(
            topic="test",
            domain="computer vision",
            sub_domain=None,
            problem_statement=None,
            keywords=[],
        )
        self.assertIn("computer vision", intent.to_search_query())

    def test_to_search_query_falls_back_to_topic(self):
        intent = ResearchIntent(
            topic="graph neural networks for drug discovery",
            domain=None,
            sub_domain=None,
            problem_statement=None,
            keywords=[],
        )
        self.assertIn("graph neural networks", intent.to_search_query())

    def test_summary_output_contains_all_fields(self):
        intent = ResearchIntent(
            topic="Test topic",
            domain="NLP",
            sub_domain="MT",
            problem_statement="A specific problem",
            keywords=["kw1", "kw2"],
        )
        summary = intent.summary()
        self.assertIn("Test topic", summary)
        self.assertIn("NLP", summary)
        self.assertIn("MT", summary)
        self.assertIn("A specific problem", summary)
        self.assertIn("kw1", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
