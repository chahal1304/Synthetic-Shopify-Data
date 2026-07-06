from __future__ import annotations

import unittest
from statistics import mean

from generate import build_phase3, summarize_phase3
from validate import validate_phase3


class Phase3DemandAndPurchaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.phase3 = build_phase3()
        cls.summary = summarize_phase3(cls.phase3)

    def test_demand_covers_full_date_range_with_positive_values(self) -> None:
        self.assertEqual(self.summary["number_of_days"], 546)
        self.assertGreater(self.summary["min_demand_multiplier"], 0)

    def test_demand_has_required_uplifts(self) -> None:
        self.assertGreater(
            self.summary["weekend_average_demand"],
            self.summary["weekday_average_demand"],
        )
        self.assertGreater(
            self.summary["festival_window_average_demand"],
            self.summary["non_festival_average_demand"],
        )
        self.assertGreater(
            self.summary["salary_window_average_demand"],
            self.summary["non_salary_average_demand"],
        )

    def test_purchase_occasions_have_baskets_and_repeat_behavior(self) -> None:
        occasions = self.phase3.purchase_occasions
        self.assertGreater(len(occasions), 0)
        self.assertTrue(all(occasion.selected_variant_ids for occasion in occasions))
        self.assertTrue(any(occasion.customer_order_sequence_candidate >= 2 for occasion in occasions))
        self.assertGreater(len(self.summary["co_purchase_pair_counts"]), 0)

    def test_basket_distribution_is_skewed_to_one_or_two_items(self) -> None:
        basket_sizes = [sum(occasion.quantities) for occasion in self.phase3.purchase_occasions]
        one_or_two_share = sum(1 for size in basket_sizes if size in (1, 2)) / len(basket_sizes)
        self.assertGreaterEqual(one_or_two_share, 0.80)
        self.assertLess(mean(basket_sizes), 2.0)

    def test_phase3_validation_passes(self) -> None:
        self.assertEqual(validate_phase3(self.phase3), [])

    def test_phase3_generation_is_deterministic(self) -> None:
        repeated = build_phase3()
        self.assertEqual(self.phase3.demand_days, repeated.demand_days)
        self.assertEqual(self.phase3.purchase_occasions, repeated.purchase_occasions)


if __name__ == "__main__":
    unittest.main()
