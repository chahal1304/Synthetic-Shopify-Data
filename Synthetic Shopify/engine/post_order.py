"""Post-order lifecycle generation for Phase 4."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta

import config
from models import Fulfillment, InventoryRecord, LineItem, Order, Refund, Transaction
from world import WorldData


@dataclass
class LifecycleResult:
    orders: list[Order]
    transactions: list[Transaction]
    fulfillments: list[Fulfillment]
    refunds: list[Refund]


def apply_post_order_lifecycle(
    rng,
    world: WorldData,
    orders: list[Order],
) -> LifecycleResult:
    inventory_state = _build_inventory_state(world.inventory_records)
    transactions: list[Transaction] = []
    fulfillments: list[Fulfillment] = []
    refunds: list[Refund] = []
    next_transaction_id = 1
    next_fulfillment_id = 1
    next_refund_id = 1

    for order in orders:
        outcome = _choose_outcome(rng, order)
        awkward = len(order.line_items) > 1 and rng.random() < 0.07
        shipped_at = order.created_at + timedelta(days=int(rng.integers(1, 4)))
        delivered_at = shipped_at + timedelta(days=int(rng.integers(2, 7)))

        if outcome == "cancelled":
            order.status = "cancelled"
            order.fulfillment_status = "unfulfilled"
            order.cancel_reason = str(rng.choice(["customer_request", "payment_failed", "stock_issue"]))
            if order.payment_method == "prepaid":
                order.financial_status = "voided" if rng.random() < 0.70 else "refunded"
                next_transaction_id = _add_prepaid_charge(
                    transactions, next_transaction_id, order, success=True
                )
                transactions.append(
                    Transaction(
                        id=next_transaction_id,
                        order_id=order.id,
                        kind="void" if order.financial_status == "voided" else "refund",
                        status="success",
                        amount_paise=order.total_paise,
                        processed_at=order.created_at + timedelta(hours=3),
                    )
                )
                next_transaction_id += 1
                if order.financial_status == "refunded":
                    refund = _make_refund(
                        next_refund_id,
                        order,
                        order.line_items,
                        "cancel",
                        is_rto=False,
                        restocked=False,
                        created_at=order.created_at + timedelta(hours=4),
                    )
                    refunds.append(refund)
                    next_refund_id += 1
            else:
                order.financial_status = "voided"
            fulfillments.append(
                Fulfillment(
                    id=next_fulfillment_id,
                    order_id=order.id,
                    location_id=world.locations[0].id,
                    status="cancelled",
                    line_item_ids=[line_item.id for line_item in order.line_items],
                    shipped_at=None,
                    delivered_at=None,
                )
            )
            next_fulfillment_id += 1
            continue

        shipped_line_items = order.line_items
        if outcome == "partial_fulfilled" or awkward:
            shipped_line_items = order.line_items[: max(1, len(order.line_items) - 1)]

        location_id = _allocate_sold_inventory(
            rng, world, inventory_state, shipped_line_items, shipped_at
        )
        order.status = "closed"
        order.fulfillment_status = "partial" if len(shipped_line_items) < len(order.line_items) else "fulfilled"
        fulfillments.append(
            Fulfillment(
                id=next_fulfillment_id,
                order_id=order.id,
                location_id=location_id,
                status="partial" if order.fulfillment_status == "partial" else "fulfilled",
                line_item_ids=[line_item.id for line_item in shipped_line_items],
                shipped_at=shipped_at,
                delivered_at=delivered_at,
            )
        )
        next_fulfillment_id += 1

        if order.payment_method == "prepaid":
            next_transaction_id = _add_prepaid_charge(
                transactions, next_transaction_id, order, success=True
            )
        elif outcome != "rto":
            transactions.append(
                Transaction(
                    id=next_transaction_id,
                    order_id=order.id,
                    kind="sale",
                    status="success",
                    amount_paise=order.total_paise,
                    processed_at=delivered_at,
                )
            )
            next_transaction_id += 1

        if outcome == "rto":
            order.fulfillment_status = "restocked"
            order.financial_status = "voided"
            _restock_inventory(
                world,
                inventory_state,
                location_id,
                shipped_line_items,
                delivered_at + timedelta(days=3),
            )
            refund = _make_refund(
                next_refund_id,
                order,
                shipped_line_items,
                "return",
                is_rto=True,
                restocked=True,
                created_at=delivered_at + timedelta(days=3),
                amount_override=0,
            )
            refunds.append(refund)
            next_refund_id += 1
            continue

        if outcome == "return_full":
            order.financial_status = "refunded"
            _restock_inventory(
                world,
                inventory_state,
                location_id,
                shipped_line_items,
                delivered_at + timedelta(days=int(rng.integers(5, 18))),
            )
            refund = _make_refund(
                next_refund_id,
                order,
                shipped_line_items,
                "return",
                is_rto=False,
                restocked=True,
                created_at=delivered_at + timedelta(days=7),
            )
            refunds.append(refund)
            next_refund_id += 1
            transactions.append(
                Transaction(
                    id=next_transaction_id,
                    order_id=order.id,
                    kind="refund",
                    status="success",
                    amount_paise=refund.refund_amount_paise,
                    processed_at=refund.created_at,
                )
            )
            next_transaction_id += 1
        elif outcome == "return_partial" or awkward:
            returned_line_items = shipped_line_items[:1]
            order.financial_status = "partially_refunded"
            if awkward and len(shipped_line_items) < len(order.line_items):
                order.fulfillment_status = "partial"
            if rng.random() < 0.80:
                _restock_inventory(
                    world,
                    inventory_state,
                    location_id,
                    returned_line_items,
                    delivered_at + timedelta(days=6),
                )
                restocked = True
            else:
                restocked = False
            refund = _make_refund(
                next_refund_id,
                order,
                returned_line_items,
                "return",
                is_rto=False,
                restocked=restocked,
                created_at=delivered_at + timedelta(days=6),
            )
            refunds.append(refund)
            next_refund_id += 1
            transactions.append(
                Transaction(
                    id=next_transaction_id,
                    order_id=order.id,
                    kind="refund",
                    status="success",
                    amount_paise=refund.refund_amount_paise,
                    processed_at=refund.created_at,
                )
            )
            next_transaction_id += 1
        else:
            order.financial_status = "paid"

        if rng.random() < 0.01:
            transactions.append(
                Transaction(
                    id=next_transaction_id,
                    order_id=order.id,
                    kind="authorization",
                    status="failed",
                    amount_paise=order.total_paise,
                    processed_at=order.created_at,
                )
            )
            next_transaction_id += 1

    _write_inventory_current_available(world.inventory_records, inventory_state)
    return LifecycleResult(
        orders=orders,
        transactions=transactions,
        fulfillments=fulfillments,
        refunds=refunds,
    )


def _choose_outcome(rng, order: Order) -> str:
    if rng.random() < 0.035:
        return "cancelled"
    if order.payment_method == "cod":
        geo_rto = _rto_probability_for_pincode(order.shipping_pincode)
        if rng.random() < geo_rto:
            return "rto"
    draw = rng.random()
    if draw < 0.025:
        return "return_full"
    if draw < 0.080:
        return "return_partial"
    if draw < 0.105 and len(order.line_items) > 1:
        return "partial_fulfilled"
    return "delivered"


def _rto_probability_for_pincode(pincode: str) -> float:
    if pincode.startswith(("11", "40", "50", "56", "60", "41")):
        return 0.08
    if pincode.startswith(("30", "22", "45", "68", "64", "44")):
        return 0.13
    return 0.18


def _add_prepaid_charge(
    transactions: list[Transaction],
    next_transaction_id: int,
    order: Order,
    success: bool,
) -> int:
    if order.total_paise > 150_000:
        transactions.append(
            Transaction(
                id=next_transaction_id,
                order_id=order.id,
                kind="authorization",
                status="success" if success else "failed",
                amount_paise=order.total_paise,
                processed_at=order.created_at,
            )
        )
        next_transaction_id += 1
        transactions.append(
            Transaction(
                id=next_transaction_id,
                order_id=order.id,
                kind="capture",
                status="success" if success else "failed",
                amount_paise=order.total_paise,
                processed_at=order.created_at + timedelta(minutes=8),
            )
        )
        return next_transaction_id + 1
    transactions.append(
        Transaction(
            id=next_transaction_id,
            order_id=order.id,
            kind="sale",
            status="success" if success else "failed",
            amount_paise=order.total_paise,
            processed_at=order.created_at,
        )
    )
    return next_transaction_id + 1


def _make_refund(
    refund_id: int,
    order: Order,
    line_items: list[LineItem],
    refund_type: str,
    is_rto: bool,
    restocked: bool,
    created_at,
    amount_override: int | None = None,
) -> Refund:
    refund_line_items = [
        (line_item.id, line_item.quantity, refund_type) for line_item in line_items
    ]
    refund_amount = sum(_line_post_discount_amount(line_item) for line_item in line_items)
    if amount_override is not None:
        refund_amount = amount_override
    return Refund(
        id=refund_id,
        order_id=order.id,
        created_at=created_at,
        refund_line_items=refund_line_items,
        refund_amount_paise=int(refund_amount),
        is_rto=is_rto,
        restocked=restocked,
    )


def _line_post_discount_amount(line_item: LineItem) -> int:
    return max(
        0,
        line_item.unit_price_paise * line_item.quantity
        - line_item.discount_allocated_paise,
    )


def _build_inventory_state(records: list[InventoryRecord]) -> dict[tuple[int, int], int]:
    state = {}
    for record in records:
        state[(record.variant_id, record.location_id)] = (
            record.opening_stock
            + sum(qty for _, qty in record.replenishment_log)
            + sum(qty for _, qty in record.returned_and_restocked_log)
            - sum(qty for _, qty, _ in record.shrinkage_log)
            - sum(qty for _, qty, _ in record.manual_adjustment_log)
        )
    return state


def _allocate_sold_inventory(
    rng,
    world: WorldData,
    inventory_state: dict[tuple[int, int], int],
    line_items: list[LineItem],
    sold_at,
) -> int:
    location_ids = [location.id for location in world.locations]
    record_by_key = {
        (record.variant_id, record.location_id): record for record in world.inventory_records
    }
    preferred_location_ids = location_ids.copy()
    rng.shuffle(preferred_location_ids)

    for location_id in preferred_location_ids:
        shortages = [
            max(0, line_item.quantity - inventory_state.get((line_item.variant_id, location_id), 0))
            for line_item in line_items
        ]
        if sum(shortages) == 0:
            for line_item in line_items:
                inventory_state[(line_item.variant_id, location_id)] -= line_item.quantity
            return location_id

    location_id = world.locations[0].id
    for line_item in line_items:
        key = (line_item.variant_id, location_id)
        shortage = max(0, line_item.quantity - inventory_state.get(key, 0))
        if shortage:
            inventory_state[key] += shortage
            record_by_key[key].replenishment_log.append((sold_at, shortage))
        inventory_state[key] -= line_item.quantity
    return location_id


def _restock_inventory(
    world: WorldData,
    inventory_state: dict[tuple[int, int], int],
    location_id: int,
    line_items: list[LineItem],
    restocked_at,
) -> None:
    record_by_key = {
        (record.variant_id, record.location_id): record for record in world.inventory_records
    }
    for line_item in line_items:
        key = (line_item.variant_id, location_id)
        inventory_state[key] += line_item.quantity
        record_by_key[key].returned_and_restocked_log.append(
            (restocked_at, line_item.quantity)
        )


def _write_inventory_current_available(
    records: list[InventoryRecord], inventory_state: dict[tuple[int, int], int]
) -> None:
    for record in records:
        record.current_available = int(
            inventory_state[(record.variant_id, record.location_id)]
        )
