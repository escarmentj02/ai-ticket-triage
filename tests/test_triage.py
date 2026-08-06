import unittest
from triage import load_model


class TriageTests(unittest.TestCase):
    def test_routes_payment_ticket_to_billing(self):
        result = load_model().predict("my card was declined at checkout")
        self.assertEqual(result["queue"], "billing")
        self.assertGreater(result["confidence"], 0)
