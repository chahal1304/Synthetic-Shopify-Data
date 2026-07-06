"""Catalog builder."""

from __future__ import annotations

from datetime import timedelta

import config
from models import Collection, Product, Variant


CATEGORIES = ("tops", "bottoms", "dresses", "outerwear", "accessories", "footwear")
CATEGORY_PROBABILITIES = (0.28, 0.20, 0.15, 0.10, 0.17, 0.10)
CATEGORY_PRICE_RANGES = {
    "tops": (699, 1899),
    "bottoms": (999, 2499),
    "dresses": (1499, 3499),
    "outerwear": (1999, 4999),
    "accessories": (299, 1299),
    "footwear": (1299, 3299),
}
CATEGORY_SIZES = {
    "tops": ("XS", "S", "M", "L", "XL"),
    "bottoms": ("28", "30", "32", "34", "36"),
    "dresses": ("XS", "S", "M", "L", "XL"),
    "outerwear": ("S", "M", "L", "XL"),
    "accessories": ("OS",),
    "footwear": ("6", "7", "8", "9", "10"),
}
COLOURS = ("Black", "White", "Navy", "Olive", "Maroon", "Beige", "Pink", "Denim")
LIFECYCLE_PROBABILITIES = {
    "evergreen": 0.55,
    "seasonal": 0.25,
    "limited_edition": 0.12,
    "launch_success": 0.04,
    "launch_failure": 0.04,
}


def _slug(value: str) -> str:
    return value.replace(" ", "-").upper()


def _launch_date_for(rng, product_index: int, product_count: int) -> object:
    total_days = (config.HISTORY_END.date() - config.HISTORY_START.date()).days
    collection_anchor = int((product_index / max(product_count - 1, 1)) * total_days)
    jitter = int(rng.integers(-10, 11))
    day = min(max(collection_anchor + jitter, 0), total_days)
    return config.HISTORY_START + timedelta(days=day, hours=10)


def build_catalog(
    rng,
    product_count: int = config.TARGET_PRODUCTS,
    target_variant_count: int = config.TARGET_VARIANTS,
) -> tuple[list[Product], list[Variant], list[Collection]]:
    if not config.PRODUCT_COUNT_RANGE[0] <= product_count <= config.PRODUCT_COUNT_RANGE[1]:
        raise ValueError("Product count is outside the configured Phase 2 range.")
    if not config.VARIANT_COUNT_RANGE[0] <= target_variant_count <= config.VARIANT_COUNT_RANGE[1]:
        raise ValueError("Variant count is outside the configured Phase 2 range.")

    lifecycle_labels = tuple(LIFECYCLE_PROBABILITIES)
    lifecycle_probabilities = tuple(LIFECYCLE_PROBABILITIES.values())
    popularity_weights = rng.pareto(1.35, product_count) + 0.25

    products: list[Product] = []
    for product_id in range(1, product_count + 1):
        category = str(rng.choice(CATEGORIES, p=CATEGORY_PROBABILITIES))
        lifecycle_type = str(rng.choice(lifecycle_labels, p=lifecycle_probabilities))
        products.append(
            Product(
                id=product_id,
                title=f"{category.title()} Style {product_id:03d}",
                category=category,
                launch_date=_launch_date_for(rng, product_id - 1, product_count),
                lifecycle_type=lifecycle_type,
                popularity_weight=float(popularity_weights[product_id - 1]),
                predecessor_product_id=None,
            )
        )

    _mark_special_lifecycles(products)

    variants: list[Variant] = []
    variant_id = 1
    base_variant_counts = [1 if product.category == "accessories" else 2 for product in products]
    while sum(base_variant_counts) < target_variant_count:
        idx = int(rng.integers(0, product_count))
        if base_variant_counts[idx] < 5:
            base_variant_counts[idx] += 1

    for product, variant_count in zip(products, base_variant_counts, strict=True):
        sizes = list(CATEGORY_SIZES[product.category])
        colours = list(rng.choice(COLOURS, size=min(len(COLOURS), max(2, variant_count)), replace=False))
        combos = [(size, colour) for size in sizes for colour in colours]
        rng.shuffle(combos)
        low_rupees, high_rupees = CATEGORY_PRICE_RANGES[product.category]
        base_price_rupees = int(rng.integers(low_rupees, high_rupees + 1))
        base_price_paise = base_price_rupees * 100

        for size, colour in combos[:variant_count]:
            sku_missing = rng.random() < 0.05
            compare_at_price = None
            if rng.random() < 0.35:
                compare_at_price = int(round(base_price_paise * 1.25 / 100)) * 100
            variants.append(
                Variant(
                    id=variant_id,
                    product_id=product.id,
                    size=size,
                    colour=colour,
                    sku=None if sku_missing else f"{_slug(product.category[:3])}-{product.id:03d}-{_slug(colour[:3])}-{size}",
                    base_price_paise=base_price_paise,
                    compare_at_price_paise=compare_at_price,
                    cogs_paise=int(round(base_price_paise * float(rng.uniform(0.32, 0.48)) / 100)) * 100,
                    weight_grams=int(rng.integers(100, 901)),
                )
            )
            variant_id += 1

    collections = [
        Collection(
            id=index + 1,
            title=f"{category.title()} Collection",
            member_product_ids=[product.id for product in products if product.category == category],
        )
        for index, category in enumerate(CATEGORIES)
    ]
    collections.append(
        Collection(
            id=len(collections) + 1,
            title="New Arrivals",
            member_product_ids=[
                product.id
                for product in sorted(products, key=lambda item: item.launch_date, reverse=True)[:30]
            ],
        )
    )

    return products, variants, collections


def _mark_special_lifecycles(products: list[Product]) -> None:
    mid_window_products = sorted(
        products,
        key=lambda product: abs(
            (
                product.launch_date
                - (config.HISTORY_START + (config.HISTORY_END - config.HISTORY_START) / 2)
            ).days
        ),
    )
    if len(mid_window_products) >= 2:
        mid_window_products[0].lifecycle_type = "launch_success"
        mid_window_products[1].lifecycle_type = "launch_failure"

    by_category: dict[str, list[Product]] = {}
    for product in products:
        by_category.setdefault(product.category, []).append(product)
    for category_products in by_category.values():
        category_products.sort(key=lambda product: product.launch_date)
        if len(category_products) >= 2:
            earlier, later = category_products[0], category_products[-1]
            later.predecessor_product_id = earlier.id
            break
