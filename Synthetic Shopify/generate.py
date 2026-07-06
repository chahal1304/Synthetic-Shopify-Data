"""Generation checkpoints through Phase 5."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from statistics import mean

import config
from engine.demand import DemandDay, build_daily_demand
from engine.order_builder import OrderBuildResult, build_orders_from_occasions
from engine.patterns import CausalGroundTruthRecord, build_phase5_artifacts
from engine.post_order import LifecycleResult, apply_post_order_lifecycle
from engine.purchase import PurchaseOccasion, simulate_purchase_occasions
from models import DiscountApplication, Fulfillment, LineItem, Order, Refund, Transaction
from outputs import export_phase6_outputs, validate_phase6_outputs
from world import WorldData
from world.catalog import build_catalog
from world.customers import build_customers
from world.inventory import build_inventory_records
from world.locations import build_locations


@dataclass
class Phase3Data:
    world: WorldData
    demand_days: list[DemandDay]
    purchase_occasions: list[PurchaseOccasion]


@dataclass
class Phase4Data:
    world: WorldData
    demand_days: list[DemandDay]
    purchase_occasions: list[PurchaseOccasion]
    orders: list[Order]
    line_items: list[LineItem]
    discount_applications: list[DiscountApplication]
    transactions: list[Transaction]
    fulfillments: list[Fulfillment]
    refunds: list[Refund]


@dataclass
class Phase5Data(Phase4Data):
    causal_ground_truth: list[CausalGroundTruthRecord]
    ground_truth: dict[str, object]


def build_world(seed: int = config.SEED) -> WorldData:
    rng = config.create_rng(seed)
    customers = build_customers(rng)
    products, variants, collections = build_catalog(rng)
    locations = build_locations(config.TARGET_FULFILLMENT_LOCATIONS)
    inventory_records = build_inventory_records(rng, products, variants, locations)
    return WorldData(
        customers=customers,
        products=products,
        variants=variants,
        locations=locations,
        inventory_records=inventory_records,
        collections=collections,
    )


def build_phase3(seed: int = config.SEED) -> Phase3Data:
    rng = config.create_rng(seed)
    customers = build_customers(rng)
    products, variants, collections = build_catalog(rng)
    locations = build_locations(config.TARGET_FULFILLMENT_LOCATIONS)
    inventory_records = build_inventory_records(rng, products, variants, locations)
    world = WorldData(
        customers=customers,
        products=products,
        variants=variants,
        locations=locations,
        inventory_records=inventory_records,
        collections=collections,
    )
    demand_days = build_daily_demand(rng)
    purchase_occasions = simulate_purchase_occasions(rng, world, demand_days)
    return Phase3Data(
        world=world,
        demand_days=demand_days,
        purchase_occasions=purchase_occasions,
    )


def build_phase4(seed: int = config.SEED) -> Phase4Data:
    rng = config.create_rng(seed)
    customers = build_customers(rng)
    products, variants, collections = build_catalog(rng)
    locations = build_locations(config.TARGET_FULFILLMENT_LOCATIONS)
    inventory_records = build_inventory_records(rng, products, variants, locations)
    world = WorldData(
        customers=customers,
        products=products,
        variants=variants,
        locations=locations,
        inventory_records=inventory_records,
        collections=collections,
    )
    demand_days = build_daily_demand(rng)
    purchase_occasions = simulate_purchase_occasions(rng, world, demand_days)
    order_build = build_orders_from_occasions(rng, world, purchase_occasions)
    lifecycle = apply_post_order_lifecycle(rng, world, order_build.orders)
    return Phase4Data(
        world=world,
        demand_days=demand_days,
        purchase_occasions=purchase_occasions,
        orders=lifecycle.orders,
        line_items=order_build.line_items,
        discount_applications=order_build.discount_applications,
        transactions=lifecycle.transactions,
        fulfillments=lifecycle.fulfillments,
        refunds=lifecycle.refunds,
    )


def build_phase5(seed: int = config.SEED) -> Phase5Data:
    phase4 = build_phase4(seed)
    rng = config.create_rng(seed + 5)
    causal_ground_truth, ground_truth = build_phase5_artifacts(rng, phase4)
    return Phase5Data(
        world=phase4.world,
        demand_days=phase4.demand_days,
        purchase_occasions=phase4.purchase_occasions,
        orders=phase4.orders,
        line_items=phase4.line_items,
        discount_applications=phase4.discount_applications,
        transactions=phase4.transactions,
        fulfillments=phase4.fulfillments,
        refunds=phase4.refunds,
        causal_ground_truth=causal_ground_truth,
        ground_truth=ground_truth,
    )


def summarize_world(world: WorldData) -> dict[str, object]:
    variant_location_pairs = {
        (record.variant_id, record.location_id) for record in world.inventory_records
    }
    expected_inventory_records = len(world.variants) * len(world.locations)
    sku_missing_rate = _rate(variant.sku is None or variant.sku == "" for variant in world.variants)
    phone_missing_rate = _rate(customer.phone is None for customer in world.customers)
    duplicate_customer_rate = _rate(
        customer.duplicate_of_customer_id is not None for customer in world.customers
    )
    top_product_count = max(1, round(len(world.products) * 0.20))
    total_popularity = sum(product.popularity_weight for product in world.products)
    top_popularity = sum(
        product.popularity_weight
        for product in sorted(world.products, key=lambda item: item.popularity_weight, reverse=True)[
            :top_product_count
        ]
    )

    return {
        "customer_count": len(world.customers),
        "product_count": len(world.products),
        "variant_count": len(world.variants),
        "location_count": len(world.locations),
        "inventory_record_count": len(world.inventory_records),
        "collection_count": len(world.collections),
        "customer_segment_distribution": dict(Counter(customer.segment for customer in world.customers)),
        "geo_tier_distribution": dict(Counter(customer.geo_tier for customer in world.customers)),
        "product_category_distribution": dict(Counter(product.category for product in world.products)),
        "lifecycle_type_distribution": dict(
            Counter(product.lifecycle_type for product in world.products)
        ),
        "sku_missing_rate": sku_missing_rate,
        "phone_missing_rate": phone_missing_rate,
        "duplicate_customer_rate": duplicate_customer_rate,
        "pareto_top_20_percent_popularity_share": top_popularity / total_popularity,
        "inventory_coverage_by_variant_location": len(variant_location_pairs)
        / expected_inventory_records,
    }


def print_world_summary(summary: dict[str, object]) -> None:
    print("Phase 2 world checkpoint")
    for key in (
        "customer_count",
        "product_count",
        "variant_count",
        "location_count",
        "inventory_record_count",
        "collection_count",
    ):
        print(f"{key}: {summary[key]}")

    for key in (
        "customer_segment_distribution",
        "geo_tier_distribution",
        "product_category_distribution",
        "lifecycle_type_distribution",
    ):
        print(f"{key}: {summary[key]}")

    for key in (
        "sku_missing_rate",
        "phone_missing_rate",
        "duplicate_customer_rate",
        "pareto_top_20_percent_popularity_share",
        "inventory_coverage_by_variant_location",
    ):
        print(f"{key}: {_format_rate(float(summary[key]))}")


def _rate(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(1 for value in values if value) / len(values)


def _format_rate(value: float) -> str:
    return f"{value:.2%}"


def summarize_phase3(phase3: Phase3Data) -> dict[str, object]:
    world = phase3.world
    demand_days = phase3.demand_days
    occasions = phase3.purchase_occasions
    variant_by_id = {variant.id: variant for variant in world.variants}
    product_by_id = {product.id: product for product in world.products}

    basket_sizes = [sum(occasion.quantities) for occasion in occasions]
    basket_values = [occasion.basket_value_paise for occasion in occasions]
    purchase_counts_by_customer = Counter(occasion.customer_id for occasion in occasions)
    zero_customers = len(world.customers) - len(purchase_counts_by_customer)
    one_customers = sum(1 for count in purchase_counts_by_customer.values() if count == 1)
    repeat_customers = sum(1 for count in purchase_counts_by_customer.values() if count >= 2)

    product_demand = Counter()
    variant_demand = Counter()
    pair_counts = Counter()
    accessory_baskets = 0
    for occasion in occasions:
        product_ids = []
        has_accessory = False
        for variant_id, quantity in zip(
            occasion.selected_variant_ids, occasion.quantities, strict=True
        ):
            variant = variant_by_id[variant_id]
            product = product_by_id[variant.product_id]
            product_ids.extend([product.id] * quantity)
            product_demand[product.id] += quantity
            variant_demand[variant_id] += quantity
            if product.category == "accessories":
                has_accessory = True
        if has_accessory:
            accessory_baskets += 1
        unique_product_ids = sorted(set(product_ids))
        for index, left_product_id in enumerate(unique_product_ids):
            for right_product_id in unique_product_ids[index + 1 :]:
                pair_counts[(left_product_id, right_product_id)] += 1

    demand_values = [day.multiplier for day in demand_days]
    weekend_values = [day.multiplier for day in demand_days if day.is_weekend]
    weekday_values = [day.multiplier for day in demand_days if not day.is_weekend]
    festival_values = [day.multiplier for day in demand_days if day.is_festival_window]
    non_festival_values = [day.multiplier for day in demand_days if not day.is_festival_window]
    salary_values = [day.multiplier for day in demand_days if day.is_salary_window]
    non_salary_values = [day.multiplier for day in demand_days if not day.is_salary_window]

    return {
        "date_range": f"{demand_days[0].date.date()} to {demand_days[-1].date.date()}",
        "number_of_days": len(demand_days),
        "min_demand_multiplier": min(demand_values),
        "mean_demand_multiplier": mean(demand_values),
        "max_demand_multiplier": max(demand_values),
        "monthly_demand_index": _monthly_demand_index(demand_days),
        "weekday_average_demand": mean(weekday_values),
        "weekend_average_demand": mean(weekend_values),
        "festival_window_average_demand": mean(festival_values) if festival_values else None,
        "non_festival_average_demand": mean(non_festival_values),
        "salary_window_average_demand": mean(salary_values),
        "non_salary_average_demand": mean(non_salary_values),
        "purchase_occasion_count": len(occasions),
        "approximate_implied_order_count": len(occasions),
        "average_basket_size": mean(basket_sizes) if basket_sizes else 0.0,
        "basket_size_distribution": dict(Counter(basket_sizes)),
        "average_basket_value_paise": int(mean(basket_values)) if basket_values else 0,
        "purchase_occasions_by_segment": dict(Counter(occasion.segment for occasion in occasions)),
        "purchase_occasions_by_geo_tier": dict(Counter(occasion.geo_tier for occasion in occasions)),
        "repeat_intent_customer_purchase_count_distribution": dict(
            Counter(purchase_counts_by_customer.values())
        ),
        "customer_purchase_bucket_distribution": {
            "0": zero_customers,
            "1": one_customers,
            "2+": repeat_customers,
        },
        "top_10_products_by_selected_demand": product_demand.most_common(10),
        "top_10_variants_by_selected_demand": variant_demand.most_common(10),
        "co_purchase_pair_counts": pair_counts.most_common(10),
        "accessory_attach_share": accessory_baskets / len(occasions) if occasions else 0.0,
        "gift_intent_share": _rate(occasion.is_gift_intent for occasion in occasions),
    }


def print_phase3_summary(summary: dict[str, object]) -> None:
    print("Phase 3 demand and purchase checkpoint")
    for key in (
        "date_range",
        "number_of_days",
        "min_demand_multiplier",
        "mean_demand_multiplier",
        "max_demand_multiplier",
        "monthly_demand_index",
        "weekday_average_demand",
        "weekend_average_demand",
        "festival_window_average_demand",
        "non_festival_average_demand",
        "salary_window_average_demand",
        "non_salary_average_demand",
        "purchase_occasion_count",
        "approximate_implied_order_count",
        "average_basket_size",
        "basket_size_distribution",
        "average_basket_value_paise",
        "purchase_occasions_by_segment",
        "purchase_occasions_by_geo_tier",
        "repeat_intent_customer_purchase_count_distribution",
        "customer_purchase_bucket_distribution",
        "top_10_products_by_selected_demand",
        "top_10_variants_by_selected_demand",
        "co_purchase_pair_counts",
    ):
        print(f"{key}: {summary[key]}")

    print(f"accessory_attach_share: {_format_rate(float(summary['accessory_attach_share']))}")
    print(f"gift_intent_share: {_format_rate(float(summary['gift_intent_share']))}")


def summarize_phase4(phase4: Phase4Data) -> dict[str, object]:
    orders = phase4.orders
    customer_geo_by_id = {
        customer.id: customer.geo_tier for customer in phase4.world.customers
    }
    return_refund_order_ids = {
        refund.order_id for refund in phase4.refunds if not refund.is_rto
    }
    rto_order_ids = {refund.order_id for refund in phase4.refunds if refund.is_rto}
    cod_orders = [order for order in orders if order.payment_method == "cod"]
    discount_orders = [order for order in orders if order.discount_total_paise > 0]
    total_discount = sum(order.discount_total_paise for order in orders)
    prepaid_discount = sum(order.prepaid_discount_paise for order in orders)
    net_merchandise = sum(
        order.subtotal_paise - order.discount_total_paise for order in orders
    )
    awkward_orders = [
        order
        for order in orders
        if order.fulfillment_status == "partial"
        and order.financial_status == "partially_refunded"
    ]

    return {
        "order_count": len(orders),
        "line_item_count": len(phase4.line_items),
        "transaction_count": len(phase4.transactions),
        "fulfillment_count": len(phase4.fulfillments),
        "refund_count": len(phase4.refunds),
        "gmv_paise": sum(order.total_paise for order in orders),
        "aov_paise": int(mean(order.total_paise for order in orders)) if orders else 0,
        "cod_share": _rate(order.payment_method == "cod" for order in orders),
        "cod_share_by_geo_tier": _cod_share_by_geo_tier(orders, customer_geo_by_id),
        "cancellation_rate": _rate(order.status == "cancelled" for order in orders),
        "refund_return_rate": len(return_refund_order_ids) / len(orders) if orders else 0.0,
        "rto_rate_among_cod_orders": len(rto_order_ids) / len(cod_orders) if cod_orders else 0.0,
        "discount_usage_rate": len(discount_orders) / len(orders) if orders else 0.0,
        "prepaid_discount_share": prepaid_discount / total_discount if total_discount else 0.0,
        "average_shipping_fee_paise": int(mean(order.shipping_total_paise for order in orders)) if orders else 0,
        "average_tax_rate": (
            sum(order.tax_total_paise for order in orders) / net_merchandise
            if net_merchandise
            else 0.0
        ),
        "gift_order_rate": _rate(order.is_gift for order in orders),
        "awkward_but_valid_order_state_rate": len(awkward_orders) / len(orders) if orders else 0.0,
        "order_financial_status_distribution": dict(
            Counter(order.financial_status for order in orders)
        ),
        "fulfillment_status_distribution": dict(
            Counter(order.fulfillment_status for order in orders)
        ),
        "payment_method_distribution": dict(
            Counter(order.payment_method for order in orders)
        ),
        "inventory_reconciliation_status": _inventory_reconciliation_status(phase4),
    }


def print_phase4_summary(summary: dict[str, object]) -> None:
    print("Phase 4 order lifecycle checkpoint")
    for key in (
        "order_count",
        "line_item_count",
        "transaction_count",
        "fulfillment_count",
        "refund_count",
        "gmv_paise",
        "aov_paise",
    ):
        print(f"{key}: {summary[key]}")

    for key in (
        "cod_share",
        "cancellation_rate",
        "refund_return_rate",
        "rto_rate_among_cod_orders",
        "discount_usage_rate",
        "prepaid_discount_share",
        "average_tax_rate",
        "gift_order_rate",
        "awkward_but_valid_order_state_rate",
    ):
        print(f"{key}: {_format_rate(float(summary[key]))}")

    print(f"cod_share_by_geo_tier: {summary['cod_share_by_geo_tier']}")
    print(f"average_shipping_fee_paise: {summary['average_shipping_fee_paise']}")
    print(
        f"order_financial_status_distribution: {summary['order_financial_status_distribution']}"
    )
    print(f"fulfillment_status_distribution: {summary['fulfillment_status_distribution']}")
    print(f"payment_method_distribution: {summary['payment_method_distribution']}")
    print(f"inventory_reconciliation_status: {summary['inventory_reconciliation_status']}")


def summarize_phase5(phase5: Phase5Data) -> dict[str, object]:
    records = phase5.causal_ground_truth
    treatment_by_geo: dict[str, list[int]] = {}
    treatment_by_segment: dict[str, list[int]] = {}
    propensity_by_segment: dict[str, list[float]] = {}
    cate_by_segment: dict[str, list[int]] = {}
    for record in records:
        treatment_by_geo.setdefault(record.geo_tier, []).append(record.assigned_treatment)
        treatment_by_segment.setdefault(record.segment, []).append(record.assigned_treatment)
        propensity_by_segment.setdefault(record.segment, []).append(record.propensity)
        cate_by_segment.setdefault(record.segment, []).append(record.treatment_effect)

    natural_qualified = [record for record in records if record.natural_qualified]
    natural_full_price = [record for record in records if not record.natural_qualified]
    randomized_holdouts = [
        record for record in records if record.assignment_arm == "randomized_holdout"
    ]
    randomized_treatments = [
        record for record in records if record.assignment_arm == "randomized_treatment"
    ]
    patterns = phase5.ground_truth["planted_patterns"]
    pattern_by_name = {pattern["pattern_name"]: pattern for pattern in patterns}

    return {
        "causal_record_count": len(records),
        "assigned_treatment_rate": _rate(record.assigned_treatment for record in records),
        "average_propensity": mean(record.propensity for record in records),
        "propensity_by_segment": {
            segment: round(mean(values), 4)
            for segment, values in propensity_by_segment.items()
        },
        "cate_by_segment": {
            segment: round(mean(values), 4)
            for segment, values in cate_by_segment.items()
        },
        "randomized_holdout_rate": len(randomized_holdouts) / len(natural_qualified)
        if natural_qualified
        else 0.0,
        "randomized_treatment_rate": len(randomized_treatments) / len(natural_full_price)
        if natural_full_price
        else 0.0,
        "treatment_rate_by_geo_tier": {
            geo_tier: round(mean(values), 4)
            for geo_tier, values in treatment_by_geo.items()
        },
        "treatment_rate_by_segment": {
            segment: round(mean(values), 4)
            for segment, values in treatment_by_segment.items()
        },
        "premium_cate": mean(cate_by_segment.get("premium", [0])),
        "discount_hunter_cate": mean(cate_by_segment.get("discount_hunter", [0])),
        "planted_pattern_count": len(patterns),
        "planted_pattern_names": [pattern["pattern_name"] for pattern in patterns],
        "hero_sku_revenue_share": pattern_by_name["hero_skus_pareto_top"]["magnitude"],
        "high_revenue_poor_retention_product_id": pattern_by_name[
            "high_revenue_poor_retention_product"
        ]["affected_ids"][0],
        "low_sales_high_clv_niche_gem_id": pattern_by_name[
            "low_sales_high_clv_niche_gem"
        ]["affected_ids"][0],
        "high_refund_loyal_product_id": pattern_by_name[
            "high_refund_but_loyal_product"
        ]["affected_ids"][0],
        "margin_destroying_discount_metadata": pattern_by_name[
            "margin_destroying_discount"
        ],
        "top_co_purchase_pair": pattern_by_name[
            "frequently_bought_together_outfit_pair"
        ]["affected_ids"],
        "accessory_attach_pattern": pattern_by_name["accessory_cross_sell"],
        "cannibalization_pair": pattern_by_name["cannibalization_pair"]["affected_ids"],
        "successful_launch_product_id": pattern_by_name["successful_launch"]["affected_ids"][0],
        "failed_launch_product_id": pattern_by_name["failed_launch"]["affected_ids"][0],
        "dead_inventory_sku_ids": pattern_by_name["dead_inventory_skus"]["affected_ids"],
        "stockout_sku_ids": pattern_by_name["stockout_skus"]["affected_ids"],
        "win_back_cohort_size": len(pattern_by_name["win_back_cohort"]["affected_ids"]),
    }


def print_phase5_summary(summary: dict[str, object]) -> None:
    print("Phase 5 causal and planted-pattern checkpoint")
    for key in (
        "causal_record_count",
        "propensity_by_segment",
        "cate_by_segment",
        "treatment_rate_by_geo_tier",
        "treatment_rate_by_segment",
        "premium_cate",
        "discount_hunter_cate",
        "planted_pattern_count",
        "planted_pattern_names",
        "hero_sku_revenue_share",
        "high_revenue_poor_retention_product_id",
        "low_sales_high_clv_niche_gem_id",
        "high_refund_loyal_product_id",
        "margin_destroying_discount_metadata",
        "top_co_purchase_pair",
        "accessory_attach_pattern",
        "cannibalization_pair",
        "successful_launch_product_id",
        "failed_launch_product_id",
        "dead_inventory_sku_ids",
        "stockout_sku_ids",
        "win_back_cohort_size",
    ):
        print(f"{key}: {summary[key]}")

    for key in (
        "assigned_treatment_rate",
        "average_propensity",
        "randomized_holdout_rate",
        "randomized_treatment_rate",
    ):
        print(f"{key}: {_format_rate(float(summary[key]))}")


def print_phase6_acceptance_report(
    manifest: dict[str, object],
    generation_seconds: float,
    output_errors: list[str],
    phase4_summary: dict[str, object],
    phase5_summary: dict[str, object],
) -> None:
    print("Phase 6 acceptance report")
    print(f"output_directory: {manifest['output_dir']}")
    print(f"generation_time_seconds: {generation_seconds:.2f}")
    print(f"total_dataset_size_bytes: {manifest['total_dataset_size_bytes']}")
    print(f"exported_files: {manifest['exported_files']}")
    print(f"row_counts_per_dataset: {manifest['row_counts']}")
    print(f"causal_ground_truth_rows: {manifest['causal_ground_truth_rows']}")
    print("validation_summary: passed" if not output_errors else "validation_summary: failed")
    print("structural_validation_summary: run `python3 validate.py` for full structural + output validation")
    print("output_serialization_summary: passed" if not output_errors else f"output_serialization_summary: {output_errors}")
    print(
        "realism_summary: "
        f"AOV={phase4_summary['aov_paise']} paise, "
        f"COD={_format_rate(float(phase4_summary['cod_share']))}, "
        f"RTO among COD={_format_rate(float(phase4_summary['rto_rate_among_cod_orders']))}, "
        f"refund/return={_format_rate(float(phase4_summary['refund_return_rate']))}, "
        f"discount usage={_format_rate(float(phase4_summary['discount_usage_rate']))}"
    )
    print(
        "causal_summary: "
        f"records={phase5_summary['causal_record_count']}, "
        f"treatment={_format_rate(float(phase5_summary['assigned_treatment_rate']))}, "
        f"premium CATE={phase5_summary['premium_cate']:.4f}, "
        f"discount_hunter CATE={phase5_summary['discount_hunter_cate']:.4f}"
    )


def _cod_share_by_geo_tier(
    orders: list[Order], customer_geo_by_id: dict[int, str]
) -> dict[str, float]:
    by_geo: dict[str, list[Order]] = {}
    for order in orders:
        if order.customer_id is None:
            continue
        by_geo.setdefault(customer_geo_by_id[order.customer_id], []).append(order)
    return {
        geo_tier: round(_rate(order.payment_method == "cod" for order in geo_orders), 4)
        for geo_tier, geo_orders in by_geo.items()
    }


def _inventory_reconciliation_status(phase4: Phase4Data) -> str:
    sold_by_key: dict[tuple[int, int], int] = {}
    line_item_by_id = {line_item.id: line_item for line_item in phase4.line_items}
    for fulfillment in phase4.fulfillments:
        if fulfillment.status not in ("fulfilled", "partial"):
            continue
        for line_item_id in fulfillment.line_item_ids:
            line_item = line_item_by_id[line_item_id]
            key = (line_item.variant_id, fulfillment.location_id)
            sold_by_key[key] = sold_by_key.get(key, 0) + line_item.quantity

    for record in phase4.world.inventory_records:
        key = (record.variant_id, record.location_id)
        expected = (
            record.opening_stock
            + sum(qty for _, qty in record.replenishment_log)
            + sum(qty for _, qty in record.returned_and_restocked_log)
            - sold_by_key.get(key, 0)
            - sum(qty for _, qty, _ in record.shrinkage_log)
            - sum(qty for _, qty, _ in record.manual_adjustment_log)
        )
        if expected != record.current_available:
            return "failed"
    return "passed"


def _monthly_demand_index(demand_days: list[DemandDay]) -> dict[str, float]:
    by_month: dict[str, list[float]] = {}
    for demand_day in demand_days:
        month_key = demand_day.date.strftime("%Y-%m")
        by_month.setdefault(month_key, []).append(demand_day.multiplier)
    first_month_average = mean(next(iter(by_month.values())))
    return {
        month_key: round(mean(values) / first_month_average, 3)
        for month_key, values in by_month.items()
    }


def main() -> None:
    started_at = time.perf_counter()
    phase5 = build_phase5()
    phase4_summary = summarize_phase4(phase5)
    phase5_summary = summarize_phase5(phase5)
    manifest = export_phase6_outputs(phase5)
    output_errors = validate_phase6_outputs(phase5, manifest)
    print_phase4_summary(phase4_summary)
    print_phase5_summary(phase5_summary)
    print_phase6_acceptance_report(
        manifest,
        time.perf_counter() - started_at,
        output_errors,
        phase4_summary,
        phase5_summary,
    )
    if output_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
