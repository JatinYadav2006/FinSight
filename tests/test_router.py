"""
Verification tests for FinSight Gate 6A deterministic Router.
"""

from __future__ import annotations

import unittest

from src.agents.router import (
    AgentType,
    CompanyTicker,
    QueryType,
    Router,
    RoutingDecision,
)


class TestRouterGate6A(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router()

    # 1. Single-company fundamental query
    def test_single_company_fundamental_query(self) -> None:
        decision = self.router.route("What was Apple's revenue growth in 2025?")
        self.assertIsInstance(decision, RoutingDecision)
        self.assertEqual(decision.query_type, QueryType.FUNDAMENTAL)
        self.assertEqual(decision.companies, [CompanyTicker.AAPL])
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.SYNTHESIS],
        )
        self.assertFalse(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)
        self.assertEqual(decision.company_source, "query_extracted")

    # 2. Single-company risk query
    def test_single_company_risk_query(self) -> None:
        decision = self.router.route("What are NVIDIA's main risk factors?")
        self.assertEqual(decision.query_type, QueryType.RISK)
        self.assertEqual(decision.companies, [CompanyTicker.NVDA])
        self.assertEqual(
            decision.agents,
            [AgentType.RISK, AgentType.SYNTHESIS],
        )
        self.assertFalse(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)

    def test_risk_query_with_business_topic_stays_risk_only(self) -> None:
        decision = self.router.route("What risks does Meta identify for its business?")
        self.assertEqual(decision.query_type, QueryType.RISK)
        self.assertEqual(decision.companies, [CompanyTicker.META])
        self.assertEqual(
            decision.agents,
            [AgentType.RISK, AgentType.SYNTHESIS],
        )

    # 3. Sentiment-style query
    def test_sentiment_style_query(self) -> None:
        decision = self.router.route("What is Meta's outlook for AI adoption?")
        self.assertEqual(decision.query_type, QueryType.SENTIMENT)
        self.assertEqual(decision.companies, [CompanyTicker.META])
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.SYNTHESIS],
        )
        self.assertFalse(decision.needs_clarification)

    # 4. Two-company comparison
    def test_two_company_comparison(self) -> None:
        decision = self.router.route(
            "Compare Microsoft and Google's cloud businesses."
        )
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(
            decision.companies,
            [CompanyTicker.MSFT, CompanyTicker.GOOGL],
        )
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.SYNTHESIS],
        )
        self.assertTrue(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)

    def test_comparison_plus_risk_query(self) -> None:
        decision = self.router.route(
            "Compare Apple's and NVIDIA's supply-chain risks"
        )
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(
            decision.companies,
            [CompanyTicker.AAPL, CompanyTicker.NVDA],
        )
        self.assertEqual(
            decision.agents,
            [AgentType.RISK, AgentType.SYNTHESIS],
        )
        self.assertTrue(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)

    def test_mixed_research_and_risk_query(self) -> None:
        decision = self.router.route(
            "What were Apple's 2025 net sales and main supply-chain risks?"
        )
        self.assertEqual(decision.query_type, QueryType.RISK)
        self.assertEqual(decision.companies, [CompanyTicker.AAPL])
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.RISK, AgentType.SYNTHESIS],
        )
        self.assertFalse(decision.needs_clarification)

    def test_comparison_mixed_research_and_risk_query(self) -> None:
        decision = self.router.route(
            "Compare Microsoft and Google's cloud strategies and regulatory risks"
        )
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(
            decision.companies,
            [CompanyTicker.MSFT, CompanyTicker.GOOGL],
        )
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.RISK, AgentType.SYNTHESIS],
        )
        self.assertTrue(decision.requires_per_company_retrieval)

    # 5. Three-company comparison
    def test_three_company_comparison(self) -> None:
        decision = self.router.route(
            "Compare Apple, Microsoft, and NVIDIA on AI investments"
        )
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(
            decision.companies,
            [CompanyTicker.AAPL, CompanyTicker.MSFT, CompanyTicker.NVDA],
        )
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.SYNTHESIS],
        )
        self.assertTrue(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)

    # 6. Query using ticker symbols (including GOOG alias)
    def test_ticker_symbols_and_goog_alias(self) -> None:
        decision = self.router.route("Compare GOOG vs META advertising revenue")
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(
            decision.companies,
            [CompanyTicker.GOOGL, CompanyTicker.META],
        )
        self.assertTrue(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)

    def test_google_and_alphabet_deduplicate_to_single_company(self) -> None:
        decision = self.router.route(
            "What are Google and Alphabet's main advertising drivers?"
        )
        self.assertEqual(decision.companies, [CompanyTicker.GOOGL])
        self.assertEqual(decision.query_type, QueryType.FUNDAMENTAL)
        self.assertFalse(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)

    def test_meta_word_boundary_does_not_match_metadata(self) -> None:
        decision = self.router.route(
            "What is Google's metadata indexing strategy?"
        )
        self.assertEqual(decision.companies, [CompanyTicker.GOOGL])
        self.assertEqual(decision.query_type, QueryType.FUNDAMENTAL)

    # 7. Ambiguous or missing company information
    def test_missing_company_information_requires_clarification(self) -> None:
        decision = self.router.route("What were net sales in 2025?")
        self.assertEqual(decision.companies, [])
        self.assertEqual(decision.company_source, "none")
        self.assertTrue(decision.needs_clarification)
        self.assertIsNotNone(decision.clarification_reason)
        self.assertEqual(decision.agents, [])
        self.assertFalse(decision.requires_per_company_retrieval)

    def test_incomplete_comparison_requires_clarification(self) -> None:
        decision = self.router.route("Compare Apple versus")
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(decision.companies, [CompanyTicker.AAPL])
        self.assertTrue(decision.needs_clarification)
        self.assertEqual(decision.agents, [])
        self.assertFalse(decision.requires_per_company_retrieval)

    # 8. Explicitly supplied company filter
    def test_explicit_company_filter_supplies_companies(self) -> None:
        decision = self.router.route(
            "Compare their cloud businesses",
            company_filters=["MSFT", "GOOG"],
        )
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(
            decision.companies,
            [CompanyTicker.MSFT, CompanyTicker.GOOGL],
        )
        self.assertEqual(decision.company_source, "explicit_filter")
        self.assertTrue(decision.requires_per_company_retrieval)
        self.assertFalse(decision.needs_clarification)
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.SYNTHESIS],
        )

    def test_explicit_company_filter_consistent_with_query(self) -> None:
        decision = self.router.route(
            "What are Apple's main risk factors?",
            company_filters=["AAPL"],
        )
        self.assertEqual(decision.query_type, QueryType.RISK)
        self.assertEqual(decision.companies, [CompanyTicker.AAPL])
        self.assertFalse(decision.needs_clarification)
        self.assertEqual(decision.agents, [AgentType.RISK, AgentType.SYNTHESIS])

    def test_explicit_company_filter_conflict_requires_clarification(self) -> None:
        decision = self.router.route(
            "What are Microsoft's main risks?",
            company_filters=["AAPL"],
        )
        self.assertTrue(decision.needs_clarification)
        self.assertIsNotNone(decision.clarification_reason)
        self.assertIn("MSFT", decision.clarification_reason)
        self.assertIn("AAPL", decision.clarification_reason)
        self.assertEqual(decision.agents, [])
        self.assertFalse(decision.requires_per_company_retrieval)

    def test_explicit_filter_with_unknown_company_in_query(self) -> None:
        decision = self.router.route(
            "What are Tesla's risks?",
            company_filters=["AAPL"],
        )
        self.assertTrue(decision.needs_clarification)
        self.assertEqual(decision.unknown_companies, ["Tesla"])
        self.assertEqual(decision.agents, [])

    def test_invalid_explicit_company_filter_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.router.route(
                "What were revenue numbers?",
                company_filters=["TSLA"],
            )

    # 9. Unknown company
    def test_unknown_company_in_query(self) -> None:
        decision = self.router.route("What was Tesla's revenue in 2025?")
        self.assertEqual(decision.companies, [])
        self.assertEqual(decision.unknown_companies, ["Tesla"])
        self.assertTrue(decision.needs_clarification)
        self.assertEqual(decision.agents, [])

    def test_mixed_supported_and_unknown_company(self) -> None:
        decision = self.router.route(
            "Compare Apple and Amazon on cloud strategy"
        )
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(decision.companies, [CompanyTicker.AAPL])
        self.assertEqual(decision.unknown_companies, ["Amazon"])
        self.assertTrue(decision.needs_clarification)
        self.assertEqual(decision.agents, [])
        self.assertFalse(decision.requires_per_company_retrieval)

    def test_financial_acronyms_not_flagged_as_unknown_companies(self) -> None:
        decision = self.router.route(
            "What were Google's FCF, COGS, and DOJ antitrust risks?"
        )
        self.assertEqual(decision.companies, [CompanyTicker.GOOGL])
        self.assertEqual(decision.unknown_companies, [])
        self.assertFalse(decision.needs_clarification)
        self.assertEqual(decision.query_type, QueryType.RISK)

    # 10. Empty or invalid query
    def test_empty_and_invalid_queries_raise_value_error(self) -> None:
        for invalid in ("", "   ", "\n\t", "???", "---"):
            with self.subTest(query=invalid):
                with self.assertRaises(ValueError):
                    self.router.route(invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
