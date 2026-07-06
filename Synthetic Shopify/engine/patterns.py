"""Causal ground truth and planted business-pattern metadata."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from math import exp, log
from statistics import mean
from typing import Any

import config
from models import Customer, LineItem, Order, Product, Refund, Variant


@dataclass
class CausalGroundTruthRecord:
    occasion_id: int
    order_id: int | None
    customer_id: int
    date: datetime
    segment: str
    geo_tier: str
    recency_days: int | None
    prior_spend_paise: int
    assigned_treatment: int
    propensity: float
    Y0: int
    Y1: int
    observed_outcome: int
    treatment_effect: int
    demand_multiplier: float
    basket_value_paise: int
    pincode: str
    channel: str
    acquisition_product_id: int | None
    natural_qualified: bool
    assignment_arm: str


TAU_BY_SEGMENT = {
    "premium": 0.05,
    "mainstream": 0.55,
    "budget": 0.75,
    "discount_hunter": 1.35,
    "gifter": 0.65,
}

BASE_PROPENSITY_BY_SEGMENT = {
    "premium": 0.18,
    "mainstream": 0.42,
    "budget": 0.56,
    "discount_hunter": 0.72,
    "gifter": 0.38,
}

RANDOMIZED_HOLDOUT_RATE = 0.15
RANDOMIZED_TREATMENT_RATE = 0.10


def build_phase5_artifacts(rng, phase4) -> tuple[list[CausalGroundTruthRecord], dict[str, Any]]:
    causal_ground_truth = build_causal_ground_truth(rng, phase4)
    ground_truth = build_ground_truth(phase4, causal_ground_truth)
    return causal_ground_truth, ground_truth


def build_causal_ground_truth(rng, phase4) -> list[CausalGroundTruthRecord]:
    customer_by_id = {customer.id: customer for customer in phase4.world.customers}
    order_by_id = {order.id: order for order in phase4.orders}
    first_product_by_customer = _first_product_by_customer(phase4)
    prior_state: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"last_order_at": None, "prior_spend_paise": 0}
    )
    records: list[CausalGroundTruthRecord] = []

    for occasion in sorted(phase4.purchase_occasions, key=lambda item: (item.date, item.occasion_id)):
        customer = customer_by_id[occasion.customer_id]
        order = order_by_id.get(occasion.occasion_id)
        state = prior_state[customer.id]
        recency_days = None
        if state["last_order_at"] is not None:
            recency_days = max(0, (occasion.date - state["last_order_at"]).days)

        base_propensity = _base_propensity(customer, occasion, recency_days, state["prior_spend_paise"])
        natural_qualified = bool(rng.random() < base_propensity)
        if natural_qualified and rng.random() < RANDOMIZED_HOLDOUT_RATE:
            assigned_treatment = 0
            assignment_arm = "randomized_holdout"
        elif not natural_qualified and rng.random() < RANDOMIZED_TREATMENT_RATE:
            assigned_treatment = 1
            assignment_arm = "randomized_treatment"
        else:
            assigned_treatment = int(natural_qualified)
            assignment_arm = "natural"

        propensity = (
            base_propensity * (1.0 - RANDOMIZED_HOLDOUT_RATE)
            + (1.0 - base_propensity) * RANDOMIZED_TREATMENT_RATE
        )
        propensity = _clip(propensity, 0.05, 0.95)
        p0 = _conversion_probability(occasion, customer, state["prior_spend_paise"], 0)
        p1 = _conversion_probability(occasion, customer, state["prior_spend_paise"], 1)
        shared_draw = float(rng.random())
        y0 = int(shared_draw < p0)
        y1 = int(shared_draw < p1)
        observed_outcome = y1 if assigned_treatment else y0

        records.append(
            CausalGroundTruthRecord(
                occasion_id=occasion.occasion_id,
                order_id=order.id if order is not None and observed_outcome == 1 else None,
                customer_id=customer.id,
                date=occasion.date,
                segment=customer.segment,
                geo_tier=customer.geo_tier,
                recency_days=recency_days,
                prior_spend_paise=int(state["prior_spend_paise"]),
                assigned_treatment=assigned_treatment,
                propensity=float(propensity),
                Y0=y0,
                Y1=y1,
                observed_outcome=observed_outcome,
                treatment_effect=y1 - y0,
                demand_multiplier=occasion.demand_multiplier,
                basket_value_paise=occasion.basket_value_paise,
                pincode=customer.pincode,
                channel=occasion.channel,
                acquisition_product_id=customer.acquisition_product_id
                or first_product_by_customer.get(customer.id),
                natural_qualified=natural_qualified,
                assignment_arm=assignment_arm,
            )
        )

        if order is not None:
            state["last_order_at"] = order.created_at
            state["prior_spend_paise"] += order.total_paise

    return records


def build_ground_truth(phase4, causal_ground_truth: list[CausalGroundTruthRecord]) -> dict[str, Any]:
    patterns = _build_patterns(phase4, causal_ground_truth)
    return {
        "true_tau_by_segment": TAU_BY_SEGMENT,
        "true_cate_by_segment": _cate_by_segment(causal_ground_truth),
        "campaign_windows": _campaign_windows(),
        "randomized_holdout_rate": RANDOMIZED_HOLDOUT_RATE,
        "randomized_treatment_rate": RANDOMIZED_TREATMENT_RATE,
        "treatment_propensities_by_segment": _propensity_by_segment(causal_ground_truth),
        "planted_patterns": patterns,
    }


def _base_propensity(
    customer: Customer,
    occasion,
    recency_days: int | None,
    prior_spend_paise: int,
) -> float:
    propensity = BASE_PROPENSITY_BY_SEGMENT[customer.segment]
    if customer.geo_tier == "Tier2":
        propensity += 0.03
    elif customer.geo_tier == "Tier3":
        propensity += 0.06
    if recency_days is None:
        propensity += 0.04
    elif recency_days > 90:
        propensity += 0.08
    elif recency_days < 21:
        propensity -= 0.04
    if prior_spend_paise > 700_000:
        propensity -= 0.05
    elif prior_spend_paise < 150_000:
        propensity += 0.03
    if _in_campaign_window(occasion.date):
        propensity += 0.10
    return _clip(propensity, 0.06, 0.94)


def _conversion_probability(occasion, customer: Customer, prior_spend_paise: int, discount_exposure: int) -> float:
    segment_baseline = {
        "premium": 0.45,
        "mainstream": 0.20,
        "budget": 0.05,
        "discount_hunter": 0.08,
        "gifter": 0.12,
    }[customer.segment]
    price_penalty = min(1.4, occasion.basket_value_paise / 260_000) * 0.34
    demand_bonus = log(max(occasion.demand_multiplier, 0.01)) * 0.28
    loyalty_bonus = min(0.35, prior_spend_paise / 1_000_000)
    gift_bonus = 0.20 if customer.segment == "gifter" and _in_campaign_window(occasion.date) else 0.0
    baseline_logit = -0.85 + segment_baseline + demand_bonus + loyalty_bonus + gift_bonus - price_penalty
    return _sigmoid(baseline_logit + TAU_BY_SEGMENT[customer.segment] * discount_exposure)


def _build_patterns(phase4, causal_ground_truth: list[CausalGroundTruthRecord]) -> list[dict[str, Any]]:
    product_by_id = {product.id: product for product in phase4.world.products}
    variant_by_id = {variant.id: variant for variant in phase4.world.variants}
    line_item_by_id = {line_item.id: line_item for line_item in phase4.line_items}
    customer_order_counts = Counter(order.customer_id for order in phase4.orders if order.customer_id)
    customer_spend = Counter()
    for order in phase4.orders:
        if order.customer_id:
            customer_spend[order.customer_id] += order.total_paise

    product_revenue = Counter()
    product_units = Counter()
    variant_revenue = Counter()
    variant_units = Counter()
    product_buyers: dict[int, set[int]] = defaultdict(set)
    product_orders: dict[int, set[int]] = defaultdict(set)
    order_products: dict[int, set[int]] = defaultdict(set)
    for order in phase4.orders:
        for line_item in order.line_items:
            variant = variant_by_id[line_item.variant_id]
            amount = line_item.unit_price_paise * line_item.quantity
            product_revenue[variant.product_id] += amount
            product_units[variant.product_id] += line_item.quantity
            variant_revenue[variant.id] += amount
            variant_units[variant.id] += line_item.quantity
            product_orders[variant.product_id].add(order.id)
            order_products[order.id].add(variant.product_id)
            if order.customer_id:
                product_buyers[variant.product_id].add(order.customer_id)

    refund_product_counts = Counter()
    for refund in phase4.refunds:
        for line_item_id, quantity, _refund_type in refund.refund_line_items:
            line_item = line_item_by_id[line_item_id]
            product_id = variant_by_id[line_item.variant_id].product_id
            refund_product_counts[product_id] += quantity

    hero_count = max(10, round(len(phase4.world.variants) * 0.20))
    hero_variants = [variant_id for variant_id, _ in variant_revenue.most_common(hero_count)]
    hero_share = sum(variant_revenue[variant_id] for variant_id in hero_variants) / sum(variant_revenue.values())
    high_revenue_poor_retention_product = _high_revenue_poor_retention_product(
        product_revenue, product_buyers, customer_order_counts
    )
    niche_gem_product = _niche_gem_product(product_revenue, product_buyers, customer_spend)
    high_refund_loyal_product = _high_refund_loyal_product(
        refund_product_counts, product_units, product_buyers, customer_order_counts
    )
    top_pair = _top_co_purchase_pair(order_products, product_by_id, require_no_accessory=True)
    accessory_pair = _top_accessory_pair(order_products, product_by_id)
    cannibalization_pair = _cannibalization_pair(phase4.world.products)
    successful_launch = _launch_product_id(phase4.world.products, "launch_success")
    failed_launch = _launch_product_id(phase4.world.products, "launch_failure")
    dead_variants = _dead_inventory_variants(phase4, variant_units)
    stockout_variants = _stockout_variants(phase4, variant_units)
    winback_customers = _winback_cohort(phase4)

    return [
        _pattern(
            "hero_skus_pareto_top",
            "variant",
            hero_variants,
            None,
            round(hero_share, 4),
            "Top variants account for a disproportionate share of selected revenue.",
            "Rank variants by gross line-item revenue and inspect top-10 share.",
        ),
        _pattern(
            "high_revenue_poor_retention_product",
            "product",
            [high_revenue_poor_retention_product],
            None,
            _product_revenue_magnitude(product_revenue, high_revenue_poor_retention_product),
            "A high-revenue product has a buyer base with weak repeat behavior.",
            "Compare product revenue rank against repeat purchase rate of its buyers.",
        ),
        _pattern(
            "low_sales_high_clv_niche_gem",
            "product",
            [niche_gem_product],
            None,
            _product_revenue_magnitude(product_revenue, niche_gem_product),
            "A low-sales product attracts unusually high-value customers.",
            "Look for products with low units but high buyer total spend.",
        ),
        _pattern(
            "high_refund_but_loyal_product",
            "product",
            [high_refund_loyal_product],
            None,
            refund_product_counts[high_refund_loyal_product],
            "The product has elevated returns but buyers remain loyal.",
            "Compare refund rate and buyer order counts by product.",
        ),
        _pattern(
            "margin_destroying_discount",
            "segment",
            ["premium"],
            _campaign_windows()[0],
            TAU_BY_SEGMENT["premium"],
            "Premium customers receive some discounts despite near-zero true uplift.",
            "Compare premium CATE to discount depth and order discount usage.",
        ),
        _pattern(
            "discount_abuse_segment",
            "segment",
            ["discount_hunter"],
            None,
            _cate_by_segment(causal_ground_truth)["discount_hunter"],
            "Discount hunters have high treatment propensity and high measured uplift.",
            "Segment treatment rate and CATE should both be high.",
        ),
        _pattern(
            "frequently_bought_together_outfit_pair",
            "product_pair",
            list(top_pair),
            None,
            _pair_count(order_products, top_pair),
            "A non-accessory outfit pair co-occurs more often than random pairs.",
            "Run product-pair association counts or lift.",
        ),
        _pattern(
            "accessory_cross_sell",
            "product_pair",
            list(accessory_pair),
            None,
            _pair_count(order_products, accessory_pair),
            "Accessory products attach to apparel baskets.",
            "Measure accessory attach and product-pair lift.",
        ),
        _pattern(
            "cannibalization_pair",
            "product_pair",
            list(cannibalization_pair),
            None,
            1.0,
            "A later product is linked to an earlier predecessor in the same category.",
            "Compare predecessor demand before and after the successor launch.",
        ),
        _pattern(
            "successful_launch",
            "product",
            [successful_launch],
            _date_window_for_product(product_by_id[successful_launch]),
            product_units[successful_launch],
            "Launch-success product sustains demand after launch.",
            "Inspect post-launch unit velocity.",
        ),
        _pattern(
            "failed_launch",
            "product",
            [failed_launch],
            _date_window_for_product(product_by_id[failed_launch]),
            product_units[failed_launch],
            "Launch-failure product has weak post-launch demand.",
            "Inspect post-launch unit velocity against launch-success product.",
        ),
        _pattern(
            "dead_inventory_skus",
            "variant",
            dead_variants,
            None,
            len(dead_variants),
            "Variants retain high final stock relative to sales.",
            "Rank variants by current stock with low selected units.",
        ),
        _pattern(
            "stockout_skus",
            "variant",
            stockout_variants,
            None,
            len(stockout_variants),
            "Fast-moving variants consume most available inventory.",
            "Rank variants by selected units divided by starting stock.",
        ),
        _pattern(
            "win_back_cohort",
            "customer",
            winback_customers,
            {
                "starts_at": str(config.HISTORY_START.date()),
                "ends_at": str(config.HISTORY_END.date()),
            },
            len(winback_customers),
            "Previously frequent buyers are dormant near the end of the window.",
            "Find customers with 3+ orders and no purchase in the final 90 days.",
        ),
    ]


def _pattern(
    name: str,
    entity_type: str,
    affected_ids: list[Any],
    date_window: dict[str, str] | None,
    magnitude: float | int,
    expected_signature: str,
    detection_hint: str,
) -> dict[str, Any]:
    return {
        "pattern_name": name,
        "entity_type": entity_type,
        "affected_ids": affected_ids,
        "date_window": date_window,
        "magnitude": magnitude,
        "expected_signature": expected_signature,
        "detection_hint": detection_hint,
    }


def _high_revenue_poor_retention_product(
    product_revenue: Counter,
    product_buyers: dict[int, set[int]],
    customer_order_counts: Counter,
) -> int:
    candidates = [product_id for product_id, _ in product_revenue.most_common(35)]
    return min(
        candidates,
        key=lambda product_id: _repeat_share(product_buyers[product_id], customer_order_counts),
    )


def _niche_gem_product(
    product_revenue: Counter,
    product_buyers: dict[int, set[int]],
    customer_spend: Counter,
) -> int:
    candidates = [
        product_id
        for product_id, _ in sorted(product_revenue.items(), key=lambda item: item[1])[:80]
        if product_buyers[product_id]
    ]
    return max(
        candidates,
        key=lambda product_id: mean(customer_spend[customer_id] for customer_id in product_buyers[product_id]),
    )


def _high_refund_loyal_product(
    refund_product_counts: Counter,
    product_units: Counter,
    product_buyers: dict[int, set[int]],
    customer_order_counts: Counter,
) -> int:
    candidates = [
        product_id
        for product_id, refund_units in refund_product_counts.items()
        if product_units[product_id] > 0 and product_buyers[product_id]
    ]
    return max(
        candidates,
        key=lambda product_id: (
            refund_product_counts[product_id] / product_units[product_id],
            mean(customer_order_counts[customer_id] for customer_id in product_buyers[product_id]),
        ),
    )


def _top_co_purchase_pair(
    order_products: dict[int, set[int]], product_by_id: dict[int, Product], require_no_accessory: bool
) -> tuple[int, int]:
    pair_counts = Counter()
    for product_ids in order_products.values():
        ids = sorted(product_ids)
        for index, left in enumerate(ids):
            for right in ids[index + 1 :]:
                if require_no_accessory and (
                    product_by_id[left].category == "accessories"
                    or product_by_id[right].category == "accessories"
                ):
                    continue
                pair_counts[(left, right)] += 1
    return pair_counts.most_common(1)[0][0]


def _top_accessory_pair(order_products: dict[int, set[int]], product_by_id: dict[int, Product]) -> tuple[int, int]:
    pair_counts = Counter()
    for product_ids in order_products.values():
        ids = sorted(product_ids)
        for index, left in enumerate(ids):
            for right in ids[index + 1 :]:
                if "accessories" in (product_by_id[left].category, product_by_id[right].category):
                    pair_counts[(left, right)] += 1
    return pair_counts.most_common(1)[0][0]


def _cannibalization_pair(products: list[Product]) -> tuple[int, int]:
    for product in products:
        if product.predecessor_product_id is not None:
            return (product.predecessor_product_id, product.id)
    return (products[0].id, products[-1].id)


def _launch_product_id(products: list[Product], lifecycle_type: str) -> int:
    for product in products:
        if product.lifecycle_type == lifecycle_type:
            return product.id
    return products[0].id


def _dead_inventory_variants(phase4, variant_units: Counter) -> list[int]:
    stock_by_variant = _stock_by_variant(phase4)
    candidates = sorted(
        stock_by_variant,
        key=lambda variant_id: (stock_by_variant[variant_id], -variant_units[variant_id]),
        reverse=True,
    )
    return candidates[:5]


def _stockout_variants(phase4, variant_units: Counter) -> list[int]:
    starting_stock = _starting_stock_by_variant(phase4)
    candidates = sorted(
        starting_stock,
        key=lambda variant_id: variant_units[variant_id] / max(starting_stock[variant_id], 1),
        reverse=True,
    )
    return candidates[:5]


def _winback_cohort(phase4) -> list[int]:
    orders_by_customer: dict[int, list[Order]] = defaultdict(list)
    for order in phase4.orders:
        if order.customer_id is not None:
            orders_by_customer[order.customer_id].append(order)
    cohort = []
    dormant_cutoff = config.HISTORY_END - (config.HISTORY_END - config.HISTORY_START) / 6
    for customer_id, orders in orders_by_customer.items():
        orders.sort(key=lambda order: order.created_at)
        if len(orders) >= 3 and orders[-1].created_at < dormant_cutoff:
            cohort.append(customer_id)
    return cohort[:250]


def _first_product_by_customer(phase4) -> dict[int, int]:
    variant_by_id = {variant.id: variant for variant in phase4.world.variants}
    first_product = {}
    for order in sorted(phase4.orders, key=lambda item: (item.created_at, item.id)):
        if order.customer_id is None or order.customer_id in first_product or not order.line_items:
            continue
        first_product[order.customer_id] = variant_by_id[order.line_items[0].variant_id].product_id
    return first_product


def _repeat_share(customer_ids: set[int], customer_order_counts: Counter) -> float:
    if not customer_ids:
        return 0.0
    return sum(1 for customer_id in customer_ids if customer_order_counts[customer_id] >= 2) / len(customer_ids)


def _product_revenue_magnitude(product_revenue: Counter, product_id: int) -> int:
    return int(product_revenue[product_id])


def _pair_count(order_products: dict[int, set[int]], pair: tuple[int, int]) -> int:
    return sum(1 for product_ids in order_products.values() if pair[0] in product_ids and pair[1] in product_ids)


def _date_window_for_product(product: Product) -> dict[str, str]:
    return {
        "starts_at": str(product.launch_date.date()),
        "ends_at": str(config.HISTORY_END.date()),
    }


def _stock_by_variant(phase4) -> dict[int, int]:
    stock = Counter()
    for record in phase4.world.inventory_records:
        stock[record.variant_id] += record.current_available
    return dict(stock)


def _starting_stock_by_variant(phase4) -> dict[int, int]:
    stock = Counter()
    for record in phase4.world.inventory_records:
        stock[record.variant_id] += record.opening_stock + sum(qty for _, qty in record.replenishment_log)
    return dict(stock)


def _campaign_windows() -> list[dict[str, str]]:
    windows = []
    for window in list(config.FESTIVAL_CALENDAR) + list(config.END_OF_SEASON_SALE_WINDOWS):
        windows.append(
            {
                "name": window["name"],
                "starts_at": str(window["starts_at"].date()),
                "ends_at": str(window["ends_at"].date()),
            }
        )
    return windows


def _in_campaign_window(date: datetime) -> bool:
    for window in list(config.FESTIVAL_CALENDAR) + list(config.END_OF_SEASON_SALE_WINDOWS):
        starts_at = window["starts_at"].replace(hour=0, minute=0, second=0, microsecond=0)
        ends_at = window["ends_at"].replace(hour=23, minute=59, second=59, microsecond=999999)
        if starts_at <= date <= ends_at:
            return True
    return False


def _cate_by_segment(records: list[CausalGroundTruthRecord]) -> dict[str, float]:
    by_segment: dict[str, list[int]] = defaultdict(list)
    for record in records:
        by_segment[record.segment].append(record.treatment_effect)
    return {
        segment: mean(values) if values else 0.0
        for segment, values in by_segment.items()
    }


def _propensity_by_segment(records: list[CausalGroundTruthRecord]) -> dict[str, float]:
    by_segment: dict[str, list[float]] = defaultdict(list)
    for record in records:
        by_segment[record.segment].append(record.propensity)
    return {
        segment: mean(values) if values else 0.0
        for segment, values in by_segment.items()
    }


def _clip(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + exp(-value))
