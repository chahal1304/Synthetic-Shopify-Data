"""Inventory initializer."""

from __future__ import annotations

from datetime import timedelta

import config
from models import InventoryRecord, Location, Product, Variant


def build_inventory_records(
    rng,
    products: list[Product],
    variants: list[Variant],
    locations: list[Location],
) -> list[InventoryRecord]:
    product_by_id = {product.id: product for product in products}
    records: list[InventoryRecord] = []

    for variant in variants:
        product = product_by_id[variant.product_id]
        for location in locations:
            location_factor = 1.0 if location.is_primary else 0.55
            popularity_factor = min(product.popularity_weight, 8.0)
            opening_stock = int(
                max(8, round((18 + 5 * popularity_factor) * location_factor + rng.integers(0, 12)))
            )
            reorder_point = max(4, round(opening_stock * 0.25))
            replenishment_log = []
            if product.lifecycle_type in ("evergreen", "launch_success") and rng.random() < 0.45:
                restock_date = product.launch_date + timedelta(days=int(rng.integers(45, 180)))
                if restock_date <= config.HISTORY_END:
                    replenishment_log.append((restock_date, max(8, round(opening_stock * 0.55))))

            records.append(
                InventoryRecord(
                    variant_id=variant.id,
                    location_id=location.id,
                    opening_stock=opening_stock,
                    current_available=opening_stock + sum(qty for _, qty in replenishment_log),
                    reorder_point=reorder_point,
                    replenishment_log=replenishment_log,
                    returned_and_restocked_log=[],
                    shrinkage_log=[],
                    manual_adjustment_log=[],
                    stockout_windows=[],
                )
            )

    return records
