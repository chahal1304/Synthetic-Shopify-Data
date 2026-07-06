from __future__ import annotations

import unittest

import config
from generate import build_world, summarize_world
from validate import validate_world
from world.catalog import build_catalog
from world.customers import build_customers
from world.inventory import build_inventory_records
from world.locations import build_locations


class Phase2WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.world = build_world()
        cls.summary = summarize_world(cls.world)

    def test_world_builders_meet_phase2_scale(self) -> None:
        self.assertGreaterEqual(len(self.world.customers), config.MIN_CUSTOMERS)
        self.assertGreaterEqual(len(self.world.products), config.PRODUCT_COUNT_RANGE[0])
        self.assertLessEqual(len(self.world.products), config.PRODUCT_COUNT_RANGE[1])
        self.assertGreaterEqual(len(self.world.variants), config.VARIANT_COUNT_RANGE[0])
        self.assertLessEqual(len(self.world.variants), config.VARIANT_COUNT_RANGE[1])
        self.assertGreaterEqual(
            len(self.world.locations), config.FULFILLMENT_LOCATION_COUNT_RANGE[0]
        )
        self.assertLessEqual(
            len(self.world.locations), config.FULFILLMENT_LOCATION_COUNT_RANGE[1]
        )
        self.assertEqual(
            len(self.world.inventory_records),
            len(self.world.variants) * len(self.world.locations),
        )
        self.assertGreater(len(self.world.collections), 0)

    def test_phase2_validation_passes(self) -> None:
        self.assertEqual(validate_world(self.world), [])

    def test_checkpoint_summary_contains_requested_stats(self) -> None:
        expected_keys = {
            "customer_count",
            "product_count",
            "variant_count",
            "location_count",
            "inventory_record_count",
            "collection_count",
            "customer_segment_distribution",
            "geo_tier_distribution",
            "product_category_distribution",
            "lifecycle_type_distribution",
            "sku_missing_rate",
            "phone_missing_rate",
            "duplicate_customer_rate",
            "pareto_top_20_percent_popularity_share",
            "inventory_coverage_by_variant_location",
        }
        self.assertEqual(set(self.summary), expected_keys)
        self.assertEqual(self.summary["inventory_coverage_by_variant_location"], 1.0)

    def test_world_builders_are_deterministic_for_same_seed(self) -> None:
        first_rng = config.create_rng(config.SEED)
        first_customers = build_customers(first_rng, count=200)
        second_rng = config.create_rng(config.SEED)
        second_customers = build_customers(second_rng, count=200)
        self.assertEqual(first_customers, second_customers)

        first_rng = config.create_rng(config.SEED)
        first_products, first_variants, first_collections = build_catalog(
            first_rng, product_count=160, target_variant_count=360
        )
        first_locations = build_locations(2)
        first_inventory = build_inventory_records(
            first_rng, first_products, first_variants, first_locations
        )

        second_rng = config.create_rng(config.SEED)
        second_products, second_variants, second_collections = build_catalog(
            second_rng, product_count=160, target_variant_count=360
        )
        second_locations = build_locations(2)
        second_inventory = build_inventory_records(
            second_rng, second_products, second_variants, second_locations
        )

        self.assertEqual(first_products, second_products)
        self.assertEqual(first_variants, second_variants)
        self.assertEqual(first_collections, second_collections)
        self.assertEqual(first_locations, second_locations)
        self.assertEqual(first_inventory, second_inventory)


if __name__ == "__main__":
    unittest.main()
