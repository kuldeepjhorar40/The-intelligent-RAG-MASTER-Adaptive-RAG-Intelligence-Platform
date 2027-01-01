import unittest

from rag_router import rule_based_route


class TestRuleBasedRouter(unittest.TestCase):
    def test_policy_identifier_prefers_keyword(self):
        route = rule_based_route("What does policy ID HR-2026-15 say?")
        self.assertEqual(route["strategies"][0], "keyword")

    def test_comparison_prefers_multi_hop(self):
        route = rule_based_route(
            "Compare incident escalation and normal support, and who owns each?"
        )
        self.assertEqual(route["strategies"][0], "multi_hop")

    def test_simple_question_has_semantic_route(self):
        route = rule_based_route("What is the maternity leave policy?")
        self.assertEqual(route["strategies"][0], "naive")


if __name__ == "__main__":
    unittest.main()
