from __future__ import annotations

import unittest

from generate import build_phase5, summarize_phase5
from validate import validate_phase5


class Phase5CausalAndPatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.phase5 = build_phase5()
        cls.summary = summarize_phase5(cls.phase5)

    def test_phase5_validation_passes(self) -> None:
        self.assertEqual(validate_phase5(self.phase5), [])

    def test_causal_records_cover_purchase_occasions(self) -> None:
        self.assertEqual(
            self.summary["causal_record_count"],
            len(self.phase5.purchase_occasions),
        )
        self.assertGreater(self.summary["assigned_treatment_rate"], 0.05)
        self.assertLess(self.summary["assigned_treatment_rate"], 0.95)

    def test_discount_hunter_cate_exceeds_premium_cate(self) -> None:
        self.assertGreater(
            self.summary["discount_hunter_cate"],
            self.summary["premium_cate"],
        )

    def test_randomized_assignment_rates_are_near_targets(self) -> None:
        self.assertGreaterEqual(self.summary["randomized_holdout_rate"], 0.12)
        self.assertLessEqual(self.summary["randomized_holdout_rate"], 0.18)
        self.assertGreaterEqual(self.summary["randomized_treatment_rate"], 0.08)
        self.assertLessEqual(self.summary["randomized_treatment_rate"], 0.12)

    def test_all_required_patterns_are_present(self) -> None:
        required = {
            "hero_skus_pareto_top",
            "high_revenue_poor_retention_product",
            "low_sales_high_clv_niche_gem",
            "high_refund_but_loyal_product",
            "margin_destroying_discount",
            "discount_abuse_segment",
            "frequently_bought_together_outfit_pair",
            "accessory_cross_sell",
            "cannibalization_pair",
            "successful_launch",
            "failed_launch",
            "dead_inventory_skus",
            "stockout_skus",
            "win_back_cohort",
        }
        self.assertEqual(set(self.summary["planted_pattern_names"]), required)
        self.assertEqual(self.summary["planted_pattern_count"], len(required))
        self.assertGreater(self.summary["win_back_cohort_size"], 0)

    def test_phase5_generation_is_deterministic(self) -> None:
        repeated = build_phase5()
        self.assertEqual(self.phase5.causal_ground_truth, repeated.causal_ground_truth)
        self.assertEqual(self.phase5.ground_truth, repeated.ground_truth)


if __name__ == "__main__":
    unittest.main()
