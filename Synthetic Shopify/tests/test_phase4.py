from __future__ import annotations

import unittest

from generate import build_phase4, summarize_phase4
from validate import validate_phase4


class Phase4OrderLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.phase4 = build_phase4()
        cls.summary = summarize_phase4(cls.phase4)

    def test_phase4_validation_passes(self) -> None:
        self.assertEqual(validate_phase4(self.phase4), [])

    def test_order_lifecycle_counts_are_populated(self) -> None:
        self.assertGreaterEqual(self.summary["order_count"], 25_000)
        self.assertGreater(self.summary["line_item_count"], self.summary["order_count"])
        self.assertGreater(self.summary["transaction_count"], 0)
        self.assertEqual(self.summary["fulfillment_count"], self.summary["order_count"])
        self.assertGreater(self.summary["refund_count"], 0)

    def test_phase4_realism_ranges(self) -> None:
        self.assertGreaterEqual(self.summary["aov_paise"], 80_000)
        self.assertLessEqual(self.summary["aov_paise"], 250_000)
        self.assertGreaterEqual(self.summary["cod_share"], 0.50)
        self.assertLessEqual(self.summary["cod_share"], 0.70)
        self.assertGreaterEqual(self.summary["rto_rate_among_cod_orders"], 0.08)
        self.assertLessEqual(self.summary["rto_rate_among_cod_orders"], 0.20)
        self.assertGreaterEqual(self.summary["refund_return_rate"], 0.05)
        self.assertLessEqual(self.summary["refund_return_rate"], 0.15)
        self.assertGreaterEqual(self.summary["discount_usage_rate"], 0.30)
        self.assertLessEqual(self.summary["discount_usage_rate"], 0.60)
        self.assertGreaterEqual(self.summary["gift_order_rate"], 0.04)
        self.assertLessEqual(self.summary["gift_order_rate"], 0.08)
        self.assertGreaterEqual(self.summary["awkward_but_valid_order_state_rate"], 0.02)
        self.assertLessEqual(self.summary["awkward_but_valid_order_state_rate"], 0.05)

    def test_cod_share_is_higher_outside_tier1(self) -> None:
        by_geo = self.summary["cod_share_by_geo_tier"]
        self.assertGreater(by_geo["Tier2"], by_geo["Tier1"])
        self.assertGreater(by_geo["Tier3"], by_geo["Tier1"])

    def test_inventory_reconciles(self) -> None:
        self.assertEqual(self.summary["inventory_reconciliation_status"], "passed")

    def test_phase4_generation_is_deterministic(self) -> None:
        repeated = build_phase4()
        self.assertEqual(self.phase4.orders, repeated.orders)
        self.assertEqual(self.phase4.line_items, repeated.line_items)
        self.assertEqual(self.phase4.discount_applications, repeated.discount_applications)
        self.assertEqual(self.phase4.transactions, repeated.transactions)
        self.assertEqual(self.phase4.fulfillments, repeated.fulfillments)
        self.assertEqual(self.phase4.refunds, repeated.refunds)
        self.assertEqual(self.phase4.world.inventory_records, repeated.world.inventory_records)


if __name__ == "__main__":
    unittest.main()
