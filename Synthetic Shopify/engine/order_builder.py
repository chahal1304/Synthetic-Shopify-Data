"""Order assembly from Phase 3 purchase occasions."""

from __future__ import annotations

from dataclasses import dataclass

import config
from engine.purchase import PurchaseOccasion
from models import (
    Customer,
    DiscountApplication,
    LineItem,
    Order,
    Variant,
)
from world import WorldData


@dataclass
class OrderBuildResult:
    orders: list[Order]
    line_items: list[LineItem]
    discount_applications: list[DiscountApplication]


SEGMENT_DISCOUNT_PROBABILITY = {
    "premium": 0.22,
    "mainstream": 0.38,
    "budget": 0.48,
    "discount_hunter": 0.68,
    "gifter": 0.34,
}


def build_orders_from_occasions(
    rng,
    world: WorldData,
    purchase_occasions: list[PurchaseOccasion],
) -> OrderBuildResult:
    customer_by_id = {customer.id: customer for customer in world.customers}
    variant_by_id = {variant.id: variant for variant in world.variants}

    orders: list[Order] = []
    line_items: list[LineItem] = []
    discount_applications: list[DiscountApplication] = []
    next_line_item_id = 1

    for occasion in purchase_occasions:
        customer = customer_by_id[occasion.customer_id]
        payment_method = _choose_payment_method(rng, customer)
        line_specs = [
            (variant_by_id[variant_id], quantity)
            for variant_id, quantity in zip(
                occasion.selected_variant_ids, occasion.quantities, strict=True
            )
        ]
        subtotal_paise = sum(
            variant.base_price_paise * quantity for variant, quantity in line_specs
        )
        coupon_discount_paise = _coupon_discount(rng, customer, subtotal_paise)
        prepaid_discount_paise = 0
        if payment_method == "prepaid" and rng.random() < 0.45:
            prepaid_discount_paise = min(15_000, subtotal_paise * 5 // 100)
        discount_total_paise = min(
            subtotal_paise, coupon_discount_paise + prepaid_discount_paise
        )
        line_subtotals = [
            variant.base_price_paise * quantity for variant, quantity in line_specs
        ]
        discount_allocations = _allocate_amount(discount_total_paise, line_subtotals)
        taxable_line_amounts = [
            max(0, subtotal - discount)
            for subtotal, discount in zip(line_subtotals, discount_allocations, strict=True)
        ]
        tax_allocations = [
            _tax_for_line(variant, taxable_amount)
            for (variant, _), taxable_amount in zip(
                line_specs, taxable_line_amounts, strict=True
            )
        ]
        tax_total_paise = sum(tax_allocations)
        shipping_total_paise = _shipping_fee(subtotal_paise - discount_total_paise)
        cod_fee_paise = 39_00 if payment_method == "cod" else 0
        total_paise = (
            subtotal_paise
            - discount_total_paise
            + tax_total_paise
            + shipping_total_paise
            + cod_fee_paise
        )

        order_line_items: list[LineItem] = []
        order_id = occasion.occasion_id
        for (variant, quantity), discount_allocated, tax_allocated in zip(
            line_specs, discount_allocations, tax_allocations, strict=True
        ):
            line_item = LineItem(
                id=next_line_item_id,
                order_id=order_id,
                variant_id=variant.id,
                quantity=int(quantity),
                unit_price_paise=variant.base_price_paise,
                discount_allocated_paise=int(discount_allocated),
                tax_allocated_paise=int(tax_allocated),
            )
            next_line_item_id += 1
            line_items.append(line_item)
            order_line_items.append(line_item)

        order_discount_applications: list[DiscountApplication] = []
        if discount_total_paise > 0:
            discount_application = DiscountApplication(
                order_id=order_id,
                discount_code_id=None,
                amount_deducted_paise=int(discount_total_paise),
            )
            discount_applications.append(discount_application)
            order_discount_applications.append(discount_application)

        orders.append(
            Order(
                id=order_id,
                customer_id=customer.id,
                created_at=occasion.date,
                customer_order_sequence_number=(
                    None
                    if customer.duplicate_of_customer_id is not None
                    else occasion.customer_order_sequence_candidate
                ),
                status="open",
                financial_status="pending",
                fulfillment_status="unfulfilled",
                payment_method=payment_method,
                cod_fee_paise=cod_fee_paise,
                channel=occasion.channel,
                device="mobile" if rng.random() < 0.84 else "desktop",
                shipping_pincode=customer.pincode,
                shipping_tier="express" if rng.random() < 0.12 else "standard",
                is_gift=occasion.is_gift_intent,
                line_items=order_line_items,
                discount_applications=order_discount_applications,
                subtotal_paise=int(subtotal_paise),
                discount_total_paise=int(discount_total_paise),
                prepaid_discount_paise=int(prepaid_discount_paise),
                tax_total_paise=int(tax_total_paise),
                shipping_total_paise=int(shipping_total_paise),
                total_paise=int(total_paise),
                cancel_reason=None,
            )
        )

    return OrderBuildResult(
        orders=orders,
        line_items=line_items,
        discount_applications=discount_applications,
    )


def _choose_payment_method(rng, customer: Customer) -> str:
    cod_probability = config.GEO_TIER_PARAMETERS[customer.geo_tier]["cod_share"]
    if customer.segment == "premium":
        cod_probability -= 0.10
    elif customer.segment in ("budget", "discount_hunter"):
        cod_probability += 0.05
    cod_probability = min(0.82, max(0.35, cod_probability))
    return "cod" if rng.random() < cod_probability else "prepaid"


def _coupon_discount(rng, customer: Customer, subtotal_paise: int) -> int:
    if rng.random() >= SEGMENT_DISCOUNT_PROBABILITY[customer.segment]:
        return 0
    percent = int(rng.integers(18, 31))
    cap_paise = 45_000 if customer.segment == "premium" else 60_000
    return min(cap_paise, subtotal_paise * percent // 100)


def _shipping_fee(net_merchandise_paise: int) -> int:
    if net_merchandise_paise >= 149_900:
        return 0
    if net_merchandise_paise >= 79_900:
        return 49_00
    return 79_00


def _tax_for_line(variant: Variant, taxable_amount_paise: int) -> int:
    return taxable_amount_paise * 500 // 10_000


def _allocate_amount(total_paise: int, weights: list[int]) -> list[int]:
    if total_paise <= 0:
        return [0 for _ in weights]
    weight_total = sum(weights)
    allocations = [total_paise * weight // weight_total for weight in weights]
    remainder = total_paise - sum(allocations)
    for index in range(remainder):
        allocations[index % len(allocations)] += 1
    return allocations
