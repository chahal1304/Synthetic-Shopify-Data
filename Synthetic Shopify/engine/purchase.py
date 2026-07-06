"""Purchase incidence and lightweight basket choice for Phase 3."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import numpy as np

import config
from engine.demand import DemandDay
from models import Customer, InventoryRecord, Product, Variant
from world import WorldData


@dataclass
class PurchaseOccasion:
    occasion_id: int
    customer_id: int
    date: datetime
    selected_variant_ids: list[int]
    quantities: list[int]
    segment: str
    geo_tier: str
    demand_multiplier: float
    basket_value_paise: int
    is_gift_intent: bool
    channel: str
    customer_order_sequence_candidate: int


SEGMENT_PURCHASE_FACTORS = {
    "premium": 0.95,
    "mainstream": 1.0,
    "budget": 0.90,
    "discount_hunter": 1.12,
    "gifter": 0.82,
}

SEGMENT_CATEGORY_AFFINITY = {
    "premium": {
        "tops": 0.15,
        "bottoms": 0.10,
        "dresses": 0.20,
        "outerwear": 0.30,
        "accessories": 0.05,
        "footwear": 0.10,
    },
    "mainstream": {
        "tops": 0.25,
        "bottoms": 0.18,
        "dresses": 0.08,
        "outerwear": -0.05,
        "accessories": 0.10,
        "footwear": 0.04,
    },
    "budget": {
        "tops": 0.22,
        "bottoms": 0.10,
        "dresses": -0.04,
        "outerwear": -0.25,
        "accessories": 0.20,
        "footwear": -0.05,
    },
    "discount_hunter": {
        "tops": 0.18,
        "bottoms": 0.12,
        "dresses": 0.04,
        "outerwear": -0.08,
        "accessories": 0.22,
        "footwear": 0.02,
    },
    "gifter": {
        "tops": 0.05,
        "bottoms": -0.02,
        "dresses": 0.18,
        "outerwear": 0.05,
        "accessories": 0.35,
        "footwear": 0.08,
    },
}

GEO_PURCHASE_FACTORS = {
    "Tier1": 1.06,
    "Tier2": 1.0,
    "Tier3": 0.92,
}

CO_PURCHASE_BONUS = {
    ("tops", "bottoms"): 1.25,
    ("dresses", "accessories"): 1.10,
    ("footwear", "accessories"): 0.90,
    ("tops", "accessories"): 0.55,
}


def simulate_purchase_occasions(
    rng,
    world: WorldData,
    demand_days: list[DemandDay],
) -> list[PurchaseOccasion]:
    product_by_id = {product.id: product for product in world.products}
    variants_by_product = _variants_by_product(world.variants)
    variant_by_id = {variant.id: variant for variant in world.variants}
    available_by_variant_id = _starting_inventory_by_variant(world.inventory_records)
    launched_product_ids_by_day = _launched_product_ids_by_day(world.products, demand_days)

    occasions: list[PurchaseOccasion] = []
    dropped_customers: set[int] = set()
    sequence_by_customer_id: dict[int, int] = defaultdict(int)
    occasion_id = 1

    for demand_day in demand_days:
        eligible_product_ids = [
            product_id
            for product_id in launched_product_ids_by_day[demand_day.date]
            if any(
                available_by_variant_id[variant.id] > 0
                for variant in variants_by_product.get(product_id, [])
            )
        ]
        if not eligible_product_ids:
            continue

        for customer in world.customers:
            if customer.created_at > demand_day.date or customer.id in dropped_customers:
                continue
            purchase_probability = _purchase_probability(customer, demand_day)
            if rng.random() >= purchase_probability:
                continue

            basket = _choose_basket(
                rng,
                customer,
                demand_day,
                eligible_product_ids,
                product_by_id,
                variants_by_product,
                variant_by_id,
                available_by_variant_id,
            )
            if not basket:
                continue

            selected_variant_ids = [variant_id for variant_id, _ in basket]
            quantities = [quantity for _, quantity in basket]
            basket_value = sum(
                variant_by_id[variant_id].base_price_paise * quantity
                for variant_id, quantity in basket
            )
            sequence_by_customer_id[customer.id] += 1
            occasions.append(
                PurchaseOccasion(
                    occasion_id=occasion_id,
                    customer_id=customer.id,
                    date=demand_day.date,
                    selected_variant_ids=selected_variant_ids,
                    quantities=quantities,
                    segment=customer.segment,
                    geo_tier=customer.geo_tier,
                    demand_multiplier=demand_day.multiplier,
                    basket_value_paise=int(basket_value),
                    is_gift_intent=_is_gift_intent(rng, customer, demand_day),
                    channel=customer.acquisition_channel,
                    customer_order_sequence_candidate=sequence_by_customer_id[customer.id],
                )
            )
            occasion_id += 1

            dropout_probability = min(0.65, customer.latent_dropout_prob * 0.18)
            if rng.random() < dropout_probability:
                dropped_customers.add(customer.id)

    return occasions


def _purchase_probability(customer: Customer, demand_day: DemandDay) -> float:
    segment_factor = SEGMENT_PURCHASE_FACTORS[customer.segment]
    geo_factor = GEO_PURCHASE_FACTORS[customer.geo_tier]
    base_probability = (
        customer.latent_purchase_rate_lambda
        * demand_day.multiplier
        * segment_factor
        * geo_factor
        * 0.185
    )
    return min(0.10, max(0.0, base_probability))


def _choose_basket(
    rng,
    customer: Customer,
    demand_day: DemandDay,
    eligible_product_ids: list[int],
    product_by_id: dict[int, Product],
    variants_by_product: dict[int, list[Variant]],
    variant_by_id: dict[int, Variant],
    available_by_variant_id: dict[int, int],
) -> list[tuple[int, int]]:
    target_size = int(rng.choice([1, 2, 3, 4], p=[0.68, 0.24, 0.06, 0.02]))
    if customer.segment == "gifter" and demand_day.is_festival_window and rng.random() < 0.35:
        target_size = max(target_size, 2)

    selected_product_ids: list[int] = []
    basket: list[tuple[int, int]] = []
    remaining_product_ids = list(eligible_product_ids)

    for _ in range(target_size):
        product_id = _choose_product(
            rng,
            customer,
            demand_day,
            remaining_product_ids,
            selected_product_ids,
            product_by_id,
            variants_by_product,
            available_by_variant_id,
        )
        if product_id is None:
            break
        variant = _choose_available_variant(rng, variants_by_product[product_id], available_by_variant_id)
        if variant is None:
            break

        quantity = 1
        if product_by_id[product_id].category == "accessories" and rng.random() < 0.12:
            quantity = 2
        quantity = min(quantity, available_by_variant_id[variant.id])
        if quantity <= 0:
            break

        available_by_variant_id[variant.id] -= quantity
        selected_product_ids.append(product_id)
        basket.append((variant.id, int(quantity)))
        remaining_product_ids = [candidate_id for candidate_id in remaining_product_ids if candidate_id != product_id]

    return basket


def _choose_product(
    rng,
    customer: Customer,
    demand_day: DemandDay,
    candidate_product_ids: list[int],
    selected_product_ids: list[int],
    product_by_id: dict[int, Product],
    variants_by_product: dict[int, list[Variant]],
    available_by_variant_id: dict[int, int],
) -> int | None:
    scored_candidates = []
    for product_id in candidate_product_ids:
        if not any(
            available_by_variant_id[variant.id] > 0 for variant in variants_by_product[product_id]
        ):
            continue
        product = product_by_id[product_id]
        min_price = min(variant.base_price_paise for variant in variants_by_product[product_id])
        utility = _product_utility(
            customer,
            demand_day,
            product,
            min_price,
            [product_by_id[selected_id] for selected_id in selected_product_ids],
        )
        scored_candidates.append((product_id, utility))

    if not scored_candidates:
        return None

    utilities = np.array([score for _, score in scored_candidates], dtype=float)
    utilities = utilities - np.max(utilities)
    weights = np.exp(utilities)
    probabilities = weights / weights.sum()
    selected_index = int(rng.choice(len(scored_candidates), p=probabilities))
    return scored_candidates[selected_index][0]


def _product_utility(
    customer: Customer,
    demand_day: DemandDay,
    product: Product,
    min_price_paise: int,
    selected_products: list[Product],
) -> float:
    segment_params = config.SEGMENT_PARAMETERS[customer.segment]
    category_affinity = SEGMENT_CATEGORY_AFFINITY[customer.segment][product.category]
    price_units = min_price_paise / 100_000
    price_penalty = segment_params["price_sensitivity"] * price_units * 0.42
    co_purchase_bonus = _co_purchase_bonus(product, selected_products)
    seasonal_bonus = 0.35 if demand_day.is_festival_window and product.category in ("dresses", "accessories") else 0.0
    if product.lifecycle_type == "seasonal" and demand_day.is_festival_window:
        seasonal_bonus += 0.25
    return (
        np.log1p(product.popularity_weight)
        + category_affinity
        - price_penalty
        + co_purchase_bonus
        + seasonal_bonus
    )


def _co_purchase_bonus(product: Product, selected_products: list[Product]) -> float:
    bonus = 0.0
    for selected_product in selected_products:
        categories = (selected_product.category, product.category)
        reverse_categories = (product.category, selected_product.category)
        bonus += CO_PURCHASE_BONUS.get(categories, CO_PURCHASE_BONUS.get(reverse_categories, 0.0))
    return bonus


def _is_gift_intent(rng, customer: Customer, demand_day: DemandDay) -> bool:
    probability = 0.05
    if customer.segment == "gifter":
        probability += 0.18
    if demand_day.is_festival_window:
        probability += 0.12
    return bool(rng.random() < probability)


def _variants_by_product(variants: list[Variant]) -> dict[int, list[Variant]]:
    grouped: dict[int, list[Variant]] = defaultdict(list)
    for variant in variants:
        grouped[variant.product_id].append(variant)
    return grouped


def _starting_inventory_by_variant(records: list[InventoryRecord]) -> dict[int, int]:
    inventory: dict[int, int] = defaultdict(int)
    for record in records:
        inventory[record.variant_id] += record.current_available
    return inventory


def _launched_product_ids_by_day(
    products: list[Product], demand_days: list[DemandDay]
) -> dict[datetime, list[int]]:
    launched_by_day: dict[datetime, list[int]] = {}
    products_by_launch = sorted(products, key=lambda product: product.launch_date)
    launched: list[int] = []
    cursor = 0
    for demand_day in demand_days:
        while (
            cursor < len(products_by_launch)
            and products_by_launch[cursor].launch_date <= demand_day.date
        ):
            launched.append(products_by_launch[cursor].id)
            cursor += 1
        launched_by_day[demand_day.date] = list(launched)
    return launched_by_day


def _choose_available_variant(
    rng, variants: list[Variant], available_by_variant_id: dict[int, int]
) -> Variant | None:
    available_variants = [
        variant for variant in variants if available_by_variant_id[variant.id] > 0
    ]
    if not available_variants:
        return None
    selected_index = int(rng.integers(0, len(available_variants)))
    return available_variants[selected_index]
