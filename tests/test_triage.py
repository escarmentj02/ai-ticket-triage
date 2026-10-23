import unittest
from triage import TicketTriageModel, load_model


class TriageTests(unittest.TestCase):
    def test_routes_payment_ticket_to_billing(self):
        result = load_model().predict("my card was declined at checkout")
        self.assertEqual(result["queue"], "billing")
        self.assertGreater(result["confidence"], 0)

    def test_evidence_lists_the_strongest_matching_terms_first(self):
        result = load_model().predict("my card was declined at checkout")
        contributions = [score for _, score in result["evidence"]]
        self.assertEqual(contributions, sorted(contributions, reverse=True))

    def test_fit_requires_labeled_tickets(self):
        with self.assertRaisesRegex(ValueError, "at least one labeled ticket"):
            TicketTriageModel().fit([])

    def test_prediction_requires_ticket_text(self):
        with self.assertRaisesRegex(ValueError, "ticket text must include"):
            load_model().predict("...")

    def test_prediction_requires_string_ticket_text(self):
        with self.assertRaisesRegex(ValueError, "ticket text must be a string"):
            load_model().predict(None)
