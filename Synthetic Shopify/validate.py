"""Validation through Phase 5."""

from __future__ import annotations

from dataclasses import fields
from datetime import datetime
from statistics import mean

import config
from generate import Phase3Data, Phase4Data, Phase5Data, build_phase5, summarize_world
from models import DiscountApplication, Fulfillment, LineItem, Order, Refund, Transaction, Variant
from outputs import export_phase6_outputs, validate_phase6_outputs
from world import WorldData


def validate_world(world: WorldData) -> list[str]:
    errors: list[str] = []
    errors.extend(_validate_unique_ids("customer", [customer.id for customer in world.customers]))
    errors.extend(_validate_unique_ids("product", [product.id for product in world.products]))
    errors.extend(_validate_unique_ids("variant", [variant.id for variant in world.variants]))
    errors.extend(_validate_unique_ids("location", [location.id for location in world.locations]))
    errors.extend(_validate_unique_ids("collection", [collection.id for collection in world.collections]))

    product_ids = {product.id for product in world.products}
    variant_ids = {variant.id for variant in world.variants}
    location_ids = {location.id for location in world.locations}

    for variant in world.variants:
        if variant.product_id not in product_ids:
            errors.append(f"variant {variant.id} references missing product {variant.product_id}")

    inventory_pairs = set()
    for record in world.inventory_records:
        if record.variant_id not in variant_ids:
            errors.append(f"inventory record references missing variant {record.variant_id}")
        if record.location_id not in location_ids:
            errors.append(f"inventory record references missing location {record.location_id}")
        pair = (record.variant_id, record.location_id)
        if pair in inventory_pairs:
            errors.append(f"duplicate inventory record for variant/location {pair}")
        inventory_pairs.add(pair)

    for collection in world.collections:
        for product_id in collection.member_product_ids:
            if product_id not in product_ids:
                errors.append(f"collection {collection.id} references missing product {product_id}")

    errors.extend(_validate_timestamps(world))
    errors.extend(_validate_money_fields(world.variants))
    errors.extend(_validate_configured_ranges(world))
    errors.extend(_validate_missingness_ranges(world))
    return errors


def validate_phase3(phase3: Phase3Data) -> list[str]:
    errors = validate_world(phase3.world)
    errors.extend(_validate_demand(phase3))
    errors.extend(_validate_purchase_occasions(phase3))
    return errors


def validate_phase4(phase4: Phase4Data) -> list[str]:
    errors = validate_phase3(phase4)
    errors.extend(_validate_orders(phase4))
    errors.extend(_validate_transactions(phase4))
    errors.extend(_validate_fulfillments(phase4))
    errors.extend(_validate_refunds(phase4))
    errors.extend(_validate_phase4_timestamps(phase4))
    errors.extend(_validate_phase4_money_fields(phase4))
    errors.extend(_validate_inventory_reconciliation(phase4))
    return errors


def validate_phase5(phase5: Phase5Data) -> list[str]:
    errors = validate_phase4(phase5)
    errors.extend(_validate_causal_ground_truth(phase5))
    errors.extend(_validate_ground_truth_patterns(phase5))
    return errors


def _validate_unique_ids(entity_name: str, ids: list[int]) -> list[str]:
    if len(ids) != len(set(ids)):
        return [f"{entity_name} IDs are not unique"]
    return []


def _validate_timestamps(world: WorldData) -> list[str]:
    errors: list[str] = []
    dated_records = [
        *world.customers,
        *world.products,
    ]
    for record in dated_records:
        for field in fields(record):
            value = getattr(record, field.name)
            if isinstance(value, datetime) and value.tzinfo is None:
                errors.append(f"{type(record).__name__}.{field.name} is timezone-naive")

    for record in world.inventory_records:
        logs = [
            record.replenishment_log,
            record.returned_and_restocked_log,
            record.shrinkage_log,
            record.manual_adjustment_log,
            record.stockout_windows,
        ]
        for log in logs:
            for item in log:
                for value in item:
                    if isinstance(value, datetime) and value.tzinfo is None:
                        errors.append(
                            f"InventoryRecord {record.variant_id}/{record.location_id} has timezone-naive log timestamp"
                        )
    return errors


def _validate_money_fields(variants: list[Variant]) -> list[str]:
    errors: list[str] = []
    for variant in variants:
        for field_name in ("base_price_paise", "compare_at_price_paise", "cogs_paise"):
            value = getattr(variant, field_name)
            if value is not None and not isinstance(value, int):
                errors.append(f"variant {variant.id} {field_name} is not int paise")
    return errors


def _validate_configured_ranges(world: WorldData) -> list[str]:
    errors: list[str] = []
    if len(world.customers) < config.MIN_CUSTOMERS:
        errors.append(f"customer count {len(world.customers)} is below {config.MIN_CUSTOMERS}")
    if not config.PRODUCT_COUNT_RANGE[0] <= len(world.products) <= config.PRODUCT_COUNT_RANGE[1]:
        errors.append(f"product count {len(world.products)} is outside configured range")
    if not config.VARIANT_COUNT_RANGE[0] <= len(world.variants) <= config.VARIANT_COUNT_RANGE[1]:
        errors.append(f"variant count {len(world.variants)} is outside configured range")
    if not config.FULFILLMENT_LOCATION_COUNT_RANGE[0] <= len(world.locations) <= config.FULFILLMENT_LOCATION_COUNT_RANGE[1]:
        errors.append(f"location count {len(world.locations)} is outside configured range")
    return errors


def _validate_missingness_ranges(world: WorldData) -> list[str]:
    summary = summarize_world(world)
    checks = {
        "sku_missing_rate": (0.03, 0.07),
        "phone_missing_rate": (0.15, 0.25),
        "duplicate_customer_rate": (0.015, 0.03),
    }
    errors = []
    for key, (lower, upper) in checks.items():
        value = float(summary[key])
        if not lower <= value <= upper:
            errors.append(f"{key} {value:.2%} is outside {lower:.0%}-{upper:.0%}")
    return errors


def _validate_demand(phase3: Phase3Data) -> list[str]:
    demand_days = phase3.demand_days
    errors: list[str] = []
    expected_days = (config.HISTORY_END.date() - config.HISTORY_START.date()).days + 1
    if len(demand_days) != expected_days:
        errors.append(f"demand has {len(demand_days)} days, expected {expected_days}")
    if any(day.multiplier <= 0 for day in demand_days):
        errors.append("demand contains non-positive multipliers")

    weekend_values = [day.multiplier for day in demand_days if day.is_weekend]
    weekday_values = [day.multiplier for day in demand_days if not day.is_weekend]
    if weekend_values and weekday_values and mean(weekend_values) <= mean(weekday_values):
        errors.append("weekend demand average is not greater than weekday average")

    festival_values = [day.multiplier for day in demand_days if day.is_festival_window]
    non_festival_values = [day.multiplier for day in demand_days if not day.is_festival_window]
    if festival_values and non_festival_values and mean(festival_values) <= mean(non_festival_values):
        errors.append("festival-window demand average is not greater than non-festival average")

    salary_values = [day.multiplier for day in demand_days if day.is_salary_window]
    non_salary_values = [day.multiplier for day in demand_days if not day.is_salary_window]
    if salary_values and non_salary_values and mean(salary_values) <= mean(non_salary_values):
        errors.append("salary-window demand average is not greater than non-salary average")

    return errors


def _validate_purchase_occasions(phase3: Phase3Data) -> list[str]:
    world = phase3.world
    occasions = phase3.purchase_occasions
    errors: list[str] = []

    customer_ids = {customer.id for customer in world.customers}
    variant_by_id = {variant.id: variant for variant in world.variants}
    product_by_id = {product.id: product for product in world.products}
    starting_inventory_by_variant = {}
    for record in world.inventory_records:
        starting_inventory_by_variant[record.variant_id] = (
            starting_inventory_by_variant.get(record.variant_id, 0)
            + record.opening_stock
            + sum(qty for _, qty in record.replenishment_log)
        )
    selected_quantity_by_variant = {}
    basket_sizes = []
    purchase_counts_by_customer = {}
    co_purchase_pair_count = 0

    for occasion in occasions:
        if occasion.customer_id not in customer_ids:
            errors.append(f"occasion {occasion.occasion_id} references missing customer")
        if len(occasion.selected_variant_ids) != len(occasion.quantities):
            errors.append(f"occasion {occasion.occasion_id} has mismatched variants/quantities")
            continue
        if not isinstance(occasion.basket_value_paise, int) or occasion.basket_value_paise < 0:
            errors.append(f"occasion {occasion.occasion_id} has invalid basket_value_paise")

        basket_size = sum(occasion.quantities)
        basket_sizes.append(basket_size)
        purchase_counts_by_customer[occasion.customer_id] = (
            purchase_counts_by_customer.get(occasion.customer_id, 0) + 1
        )
        product_ids_in_basket = set()
        for variant_id, quantity in zip(
            occasion.selected_variant_ids, occasion.quantities, strict=True
        ):
            if not isinstance(quantity, int) or quantity <= 0:
                errors.append(f"occasion {occasion.occasion_id} has non-positive quantity")
            variant = variant_by_id.get(variant_id)
            if variant is None:
                errors.append(f"occasion {occasion.occasion_id} references missing variant {variant_id}")
                continue
            product = product_by_id.get(variant.product_id)
            if product is None:
                errors.append(f"occasion {occasion.occasion_id} references missing product")
                continue
            if product.launch_date.date() > occasion.date.date():
                errors.append(
                    f"occasion {occasion.occasion_id} selected product {product.id} before launch"
                )
            product_ids_in_basket.add(product.id)
            selected_quantity_by_variant[variant_id] = (
                selected_quantity_by_variant.get(variant_id, 0) + quantity
            )
        if len(product_ids_in_basket) >= 2:
            co_purchase_pair_count += 1

    for variant_id, selected_qty in selected_quantity_by_variant.items():
        if selected_qty > starting_inventory_by_variant.get(variant_id, 0):
            errors.append(f"variant {variant_id} selected beyond available inventory")

    if basket_sizes:
        one_or_two_item_share = sum(1 for size in basket_sizes if size in (1, 2)) / len(basket_sizes)
        if one_or_two_item_share < 0.80:
            errors.append("basket size distribution is not mostly 1-2 items")
    else:
        errors.append("no purchase occasions were generated")

    if not any(count >= 2 for count in purchase_counts_by_customer.values()):
        errors.append("no repeat purchase behavior exists")
    if co_purchase_pair_count == 0:
        errors.append("no co-purchase baskets exist")

    return errors


def _validate_orders(phase4: Phase4Data) -> list[str]:
    errors: list[str] = []
    customer_ids = {customer.id for customer in phase4.world.customers}
    variant_ids = {variant.id for variant in phase4.world.variants}
    flat_line_items_by_order_id: dict[int, list[LineItem]] = {}
    discount_applications_by_order_id: dict[int, list[DiscountApplication]] = {}
    for line_item in phase4.line_items:
        flat_line_items_by_order_id.setdefault(line_item.order_id, []).append(line_item)
    for discount_application in phase4.discount_applications:
        discount_applications_by_order_id.setdefault(
            discount_application.order_id, []
        ).append(discount_application)

    errors.extend(_validate_unique_ids("order", [order.id for order in phase4.orders]))
    errors.extend(_validate_unique_ids("line_item", [line_item.id for line_item in phase4.line_items]))

    for order in phase4.orders:
        if order.customer_id is not None and order.customer_id not in customer_ids:
            errors.append(f"order {order.id} references missing customer")
        if not order.line_items:
            errors.append(f"order {order.id} has no line items")
        if order.line_items != flat_line_items_by_order_id.get(order.id, []):
            errors.append(f"order {order.id} nested line items do not match flat records")
        if order.discount_applications != discount_applications_by_order_id.get(order.id, []):
            errors.append(f"order {order.id} nested discount applications do not match flat records")

        for line_item in order.line_items:
            if line_item.variant_id not in variant_ids:
                errors.append(f"line item {line_item.id} references missing variant")
            if line_item.quantity <= 0:
                errors.append(f"line item {line_item.id} has non-positive quantity")

        expected_subtotal = sum(
            line_item.unit_price_paise * line_item.quantity
            for line_item in order.line_items
        )
        if expected_subtotal != order.subtotal_paise:
            errors.append(f"order {order.id} line subtotal does not reconcile")

        expected_total = (
            order.subtotal_paise
            - order.discount_total_paise
            + order.tax_total_paise
            + order.shipping_total_paise
            + order.cod_fee_paise
        )
        if expected_total != order.total_paise:
            errors.append(f"order {order.id} total does not reconcile")

        if sum(item.discount_allocated_paise for item in order.line_items) != order.discount_total_paise:
            errors.append(f"order {order.id} allocated discounts do not reconcile")
        if sum(item.tax_allocated_paise for item in order.line_items) != order.tax_total_paise:
            errors.append(f"order {order.id} allocated taxes do not reconcile")
        if sum(app.amount_deducted_paise for app in order.discount_applications) != order.discount_total_paise:
            errors.append(f"order {order.id} discount applications do not reconcile")
        if order.payment_method == "cod" and order.cod_fee_paise <= 0:
            errors.append(f"COD order {order.id} has no COD fee")
        if order.payment_method == "prepaid" and order.cod_fee_paise != 0:
            errors.append(f"prepaid order {order.id} has COD fee")
        if order.prepaid_discount_paise > order.discount_total_paise:
            errors.append(f"order {order.id} prepaid discount exceeds total discount")

    return errors


def _validate_transactions(phase4: Phase4Data) -> list[str]:
    errors: list[str] = []
    order_by_id = {order.id: order for order in phase4.orders}
    errors.extend(_validate_unique_ids("transaction", [transaction.id for transaction in phase4.transactions]))
    transactions_by_order_id: dict[int, list[Transaction]] = {}
    for transaction in phase4.transactions:
        if transaction.order_id not in order_by_id:
            errors.append(f"transaction {transaction.id} references missing order")
        transactions_by_order_id.setdefault(transaction.order_id, []).append(transaction)

    refund_order_ids = {refund.order_id for refund in phase4.refunds}
    for order in phase4.orders:
        transactions = transactions_by_order_id.get(order.id, [])
        successful_charge = any(
            transaction.status == "success"
            and transaction.kind in ("sale", "capture")
            and transaction.amount_paise == order.total_paise
            for transaction in transactions
        )
        successful_refund_or_void = any(
            transaction.status == "success"
            and transaction.kind in ("refund", "void")
            for transaction in transactions
        )
        if order.financial_status == "paid" and not successful_charge:
            errors.append(f"paid order {order.id} has no successful charge transaction")
        if order.financial_status in ("partially_refunded", "refunded"):
            if order.id not in refund_order_ids:
                errors.append(f"{order.financial_status} order {order.id} has no refund record")
            if not successful_refund_or_void:
                errors.append(f"{order.financial_status} order {order.id} has no refund transaction")
        if order.financial_status == "voided" and order.payment_method == "prepaid":
            if not successful_refund_or_void:
                errors.append(f"voided prepaid order {order.id} has no void transaction")

    return errors


def _validate_fulfillments(phase4: Phase4Data) -> list[str]:
    errors: list[str] = []
    order_by_id = {order.id: order for order in phase4.orders}
    line_item_by_id = {line_item.id: line_item for line_item in phase4.line_items}
    location_ids = {location.id for location in phase4.world.locations}
    errors.extend(_validate_unique_ids("fulfillment", [fulfillment.id for fulfillment in phase4.fulfillments]))
    fulfillments_by_order_id: dict[int, list[Fulfillment]] = {}

    for fulfillment in phase4.fulfillments:
        order = order_by_id.get(fulfillment.order_id)
        if order is None:
            errors.append(f"fulfillment {fulfillment.id} references missing order")
            continue
        if fulfillment.location_id not in location_ids:
            errors.append(f"fulfillment {fulfillment.id} references missing location")
        for line_item_id in fulfillment.line_item_ids:
            line_item = line_item_by_id.get(line_item_id)
            if line_item is None:
                errors.append(f"fulfillment {fulfillment.id} references missing line item")
            elif line_item.order_id != fulfillment.order_id:
                errors.append(f"fulfillment {fulfillment.id} references another order's line item")
        fulfillments_by_order_id.setdefault(fulfillment.order_id, []).append(fulfillment)

    for order in phase4.orders:
        fulfillments = fulfillments_by_order_id.get(order.id, [])
        statuses = {fulfillment.status for fulfillment in fulfillments}
        if order.status == "cancelled" and "cancelled" not in statuses:
            errors.append(f"cancelled order {order.id} has no cancelled fulfillment")
        if order.fulfillment_status == "fulfilled" and "fulfilled" not in statuses:
            errors.append(f"fulfilled order {order.id} has no fulfilled fulfillment")
        if order.fulfillment_status == "partial" and "partial" not in statuses:
            errors.append(f"partial order {order.id} has no partial fulfillment")
        if order.fulfillment_status == "restocked":
            if not any(refund.order_id == order.id and refund.restocked for refund in phase4.refunds):
                errors.append(f"restocked order {order.id} has no restocked refund")

    return errors


def _validate_refunds(phase4: Phase4Data) -> list[str]:
    errors: list[str] = []
    order_ids = {order.id for order in phase4.orders}
    line_item_by_id = {line_item.id: line_item for line_item in phase4.line_items}
    errors.extend(_validate_unique_ids("refund", [refund.id for refund in phase4.refunds]))

    for refund in phase4.refunds:
        if refund.order_id not in order_ids:
            errors.append(f"refund {refund.id} references missing order")
        refundable_amount = 0
        for line_item_id, quantity, _refund_type in refund.refund_line_items:
            line_item = line_item_by_id.get(line_item_id)
            if line_item is None:
                errors.append(f"refund {refund.id} references missing line item")
                continue
            if line_item.order_id != refund.order_id:
                errors.append(f"refund {refund.id} references another order's line item")
            if quantity <= 0 or quantity > line_item.quantity:
                errors.append(f"refund {refund.id} has invalid quantity")
            line_post_discount = (
                line_item.unit_price_paise * line_item.quantity
                - line_item.discount_allocated_paise
            )
            refundable_amount += line_post_discount * quantity // line_item.quantity
        if refund.refund_amount_paise > refundable_amount:
            errors.append(f"refund {refund.id} exceeds referenced post-discount amount")

    return errors


def _validate_phase4_timestamps(phase4: Phase4Data) -> list[str]:
    errors: list[str] = []
    for record in [
        *phase4.orders,
        *phase4.transactions,
        *phase4.fulfillments,
        *phase4.refunds,
    ]:
        for field in fields(record):
            value = getattr(record, field.name)
            if isinstance(value, datetime) and value.tzinfo is None:
                errors.append(f"{type(record).__name__}.{field.name} is timezone-naive")
    return errors


def _validate_phase4_money_fields(phase4: Phase4Data) -> list[str]:
    errors: list[str] = []
    order_money_fields = (
        "cod_fee_paise",
        "subtotal_paise",
        "discount_total_paise",
        "prepaid_discount_paise",
        "tax_total_paise",
        "shipping_total_paise",
        "total_paise",
    )
    line_item_money_fields = (
        "unit_price_paise",
        "discount_allocated_paise",
        "tax_allocated_paise",
    )
    for order in phase4.orders:
        for field_name in order_money_fields:
            value = getattr(order, field_name)
            if not isinstance(value, int):
                errors.append(f"order {order.id} {field_name} is not int paise")
    for line_item in phase4.line_items:
        for field_name in line_item_money_fields:
            value = getattr(line_item, field_name)
            if not isinstance(value, int):
                errors.append(f"line item {line_item.id} {field_name} is not int paise")
    for discount_application in phase4.discount_applications:
        if not isinstance(discount_application.amount_deducted_paise, int):
            errors.append("discount application amount is not int paise")
    for transaction in phase4.transactions:
        if not isinstance(transaction.amount_paise, int):
            errors.append(f"transaction {transaction.id} amount is not int paise")
    for refund in phase4.refunds:
        if not isinstance(refund.refund_amount_paise, int):
            errors.append(f"refund {refund.id} amount is not int paise")
    return errors


def _validate_inventory_reconciliation(phase4: Phase4Data) -> list[str]:
    sold_by_key: dict[tuple[int, int], int] = {}
    line_item_by_id = {line_item.id: line_item for line_item in phase4.line_items}
    for fulfillment in phase4.fulfillments:
        if fulfillment.status not in ("fulfilled", "partial"):
            continue
        for line_item_id in fulfillment.line_item_ids:
            line_item = line_item_by_id[line_item_id]
            key = (line_item.variant_id, fulfillment.location_id)
            sold_by_key[key] = sold_by_key.get(key, 0) + line_item.quantity

    errors: list[str] = []
    for record in phase4.world.inventory_records:
        key = (record.variant_id, record.location_id)
        expected = (
            record.opening_stock
            + sum(qty for _, qty in record.replenishment_log)
            + sum(qty for _, qty in record.returned_and_restocked_log)
            - sold_by_key.get(key, 0)
            - sum(qty for _, qty, _reason in record.shrinkage_log)
            - sum(qty for _, qty, _reason in record.manual_adjustment_log)
        )
        if expected != record.current_available:
            errors.append(
                f"inventory record {record.variant_id}/{record.location_id} does not reconcile"
            )
    return errors


def _validate_causal_ground_truth(phase5: Phase5Data) -> list[str]:
    errors: list[str] = []
    customer_ids = {customer.id for customer in phase5.world.customers}
    order_ids = {order.id for order in phase5.orders}
    occasion_ids = {occasion.occasion_id for occasion in phase5.purchase_occasions}
    product_ids = {product.id for product in phase5.world.products}
    records = phase5.causal_ground_truth

    if len(records) != len(phase5.purchase_occasions):
        errors.append("causal ground truth does not have one row per purchase occasion")

    by_segment: dict[str, list[int]] = {}
    natural_qualified_count = 0
    randomized_holdout_count = 0
    natural_full_price_count = 0
    randomized_treatment_count = 0

    for record in records:
        if record.occasion_id not in occasion_ids:
            errors.append(f"causal record {record.occasion_id} references missing occasion")
        if record.customer_id not in customer_ids:
            errors.append(f"causal record {record.occasion_id} references missing customer")
        if record.order_id is not None and record.order_id not in order_ids:
            errors.append(f"causal record {record.occasion_id} references missing order")
        if record.observed_outcome == 0 and record.order_id is not None:
            errors.append(f"causal record {record.occasion_id} has order_id for non-conversion")
        if record.observed_outcome == 1 and record.order_id is None:
            errors.append(f"causal record {record.occasion_id} has no order_id for conversion")
        if record.acquisition_product_id is not None and record.acquisition_product_id not in product_ids:
            errors.append(f"causal record {record.occasion_id} references missing acquisition product")
        if not 0.05 <= record.propensity <= 0.95:
            errors.append(f"causal record {record.occasion_id} propensity outside overlap bounds")
        if record.assigned_treatment not in (0, 1):
            errors.append(f"causal record {record.occasion_id} has invalid treatment")
        if record.Y0 not in (0, 1) or record.Y1 not in (0, 1):
            errors.append(f"causal record {record.occasion_id} has invalid potential outcomes")
        if record.observed_outcome not in (0, 1):
            errors.append(f"causal record {record.occasion_id} has invalid observed outcome")
        expected_observed = record.Y1 if record.assigned_treatment else record.Y0
        if record.observed_outcome != expected_observed:
            errors.append(f"causal record {record.occasion_id} observed outcome mismatch")
        if record.treatment_effect != record.Y1 - record.Y0:
            errors.append(f"causal record {record.occasion_id} treatment effect mismatch")
        by_segment.setdefault(record.segment, []).append(record.treatment_effect)
        if record.natural_qualified:
            natural_qualified_count += 1
            if record.assignment_arm == "randomized_holdout":
                randomized_holdout_count += 1
        else:
            natural_full_price_count += 1
            if record.assignment_arm == "randomized_treatment":
                randomized_treatment_count += 1

    recovered_cate = {
        segment: mean(values) for segment, values in by_segment.items() if values
    }
    ground_truth_cate = phase5.ground_truth["true_cate_by_segment"]
    for segment, cate in recovered_cate.items():
        if abs(cate - ground_truth_cate[segment]) > 1e-12:
            errors.append(f"recovered CATE for {segment} does not match ground truth")
    if recovered_cate.get("discount_hunter", 0) <= recovered_cate.get("premium", 0):
        errors.append("discount_hunter CATE is not greater than premium CATE")

    holdout_rate = randomized_holdout_count / natural_qualified_count if natural_qualified_count else 0
    treatment_rate = randomized_treatment_count / natural_full_price_count if natural_full_price_count else 0
    if not 0.12 <= holdout_rate <= 0.18:
        errors.append(f"randomized holdout rate {holdout_rate:.2%} is not near target")
    if not 0.08 <= treatment_rate <= 0.12:
        errors.append(f"randomized treatment rate {treatment_rate:.2%} is not near target")

    return errors


def _validate_ground_truth_patterns(phase5: Phase5Data) -> list[str]:
    errors: list[str] = []
    required_names = {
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
    patterns = phase5.ground_truth.get("planted_patterns", [])
    pattern_names = {pattern.get("pattern_name") for pattern in patterns}
    missing = required_names - pattern_names
    if missing:
        errors.append(f"missing planted patterns: {sorted(missing)}")

    product_ids = {product.id for product in phase5.world.products}
    variant_ids = {variant.id for variant in phase5.world.variants}
    customer_ids = {customer.id for customer in phase5.world.customers}
    valid_segments = set(config.SEGMENTS)

    for pattern in patterns:
        affected_ids = pattern.get("affected_ids", [])
        if not affected_ids:
            errors.append(f"pattern {pattern.get('pattern_name')} has no affected ids")
            continue
        entity_type = pattern.get("entity_type")
        if entity_type in ("product", "product_pair"):
            for product_id in affected_ids:
                if product_id not in product_ids:
                    errors.append(f"pattern {pattern.get('pattern_name')} references missing product")
        elif entity_type == "variant":
            for variant_id in affected_ids:
                if variant_id not in variant_ids:
                    errors.append(f"pattern {pattern.get('pattern_name')} references missing variant")
        elif entity_type == "customer":
            for customer_id in affected_ids:
                if customer_id not in customer_ids:
                    errors.append(f"pattern {pattern.get('pattern_name')} references missing customer")
        elif entity_type == "segment":
            for segment in affected_ids:
                if segment not in valid_segments:
                    errors.append(f"pattern {pattern.get('pattern_name')} references missing segment")
        else:
            errors.append(f"pattern {pattern.get('pattern_name')} has unsupported entity type")

    return errors


def main() -> None:
    phase5 = build_phase5()
    errors = validate_phase5(phase5)
    manifest = None
    if not errors:
        manifest = export_phase6_outputs(phase5)
        errors.extend(validate_phase6_outputs(phase5, manifest))
    if errors:
        print("Phase 6 validation failed")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("Phase 6 validation passed")
    if manifest is not None:
        print(f"output_directory: {manifest['output_dir']}")
        print(f"exported_files: {len(manifest['exported_files'])}")


if __name__ == "__main__":
    main()
