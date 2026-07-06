"""Canonical internal entity shapes for the synthetic commerce dataset."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal


Segment = Literal["premium", "mainstream", "budget", "discount_hunter", "gifter"]
GeoTier = Literal["Tier1", "Tier2", "Tier3"]
ProductLifecycleType = Literal[
    "evergreen", "seasonal", "limited_edition", "launch_success", "launch_failure"
]
DiscountValueType = Literal["fixed", "percent"]
PaymentMethodIntent = Literal["cod", "prepaid", "unknown"]
OrderStatus = Literal["open", "cancelled", "closed"]
FinancialStatus = Literal["pending", "paid", "partially_refunded", "refunded", "voided"]
FulfillmentStatus = Literal["unfulfilled", "partial", "fulfilled", "restocked"]
PaymentMethod = Literal["cod", "prepaid"]
Device = Literal["mobile", "desktop"]
TransactionKind = Literal["authorization", "capture", "sale", "refund", "void"]
TransactionStatus = Literal["success", "pending", "failed"]
FulfillmentEventStatus = Literal["pending", "partial", "fulfilled", "cancelled"]
RefundType = Literal["return", "cancel"]

CheckoutLineItem = tuple[int, int]
RefundLineItem = tuple[int, int, RefundType]


@dataclass
class Customer:
    id: int
    created_at: datetime
    first_name: str
    last_name: str
    email: str | None
    phone: str | None
    segment: Segment
    geo_tier: GeoTier
    pincode: str
    city: str
    latent_purchase_rate_lambda: float
    latent_dropout_prob: float
    acquisition_channel: str
    acquisition_utm: str | None
    acquisition_product_id: int | None
    contactable: bool
    duplicate_of_customer_id: int | None


@dataclass
class Product:
    id: int
    title: str
    category: str
    launch_date: datetime
    lifecycle_type: ProductLifecycleType
    popularity_weight: float
    predecessor_product_id: int | None


@dataclass
class Variant:
    id: int
    product_id: int
    size: str
    colour: str
    sku: str | None
    base_price_paise: int
    compare_at_price_paise: int | None
    cogs_paise: int
    weight_grams: int


@dataclass
class Location:
    id: int
    name: str
    city: str
    is_primary: bool


@dataclass
class InventoryRecord:
    variant_id: int
    location_id: int
    opening_stock: int
    current_available: int
    reorder_point: int
    replenishment_log: list[tuple[datetime, int]]
    returned_and_restocked_log: list[tuple[datetime, int]]
    shrinkage_log: list[tuple[datetime, int, str]]
    manual_adjustment_log: list[tuple[datetime, int, str]]
    stockout_windows: list[tuple[datetime, datetime]]


@dataclass
class Collection:
    id: int
    title: str
    member_product_ids: list[int]


@dataclass
class DiscountCode:
    id: int
    code: str
    value_type: DiscountValueType
    value: int
    starts_at: datetime
    ends_at: datetime
    is_randomized_holdout_arm: bool
    target_segment: str | None


@dataclass
class Checkout:
    id: int
    customer_id: int | None
    created_at: datetime
    completed_at: datetime | None
    email: str | None
    line_items: list[CheckoutLineItem]
    discount_code_id: int | None
    subtotal_paise: int
    discount_total_paise: int
    shipping_pincode: str
    payment_method_intent: PaymentMethodIntent
    abandoned_reason: str | None
    resulting_order_id: int | None


@dataclass
class LineItem:
    id: int
    order_id: int
    variant_id: int
    quantity: int
    unit_price_paise: int
    discount_allocated_paise: int
    tax_allocated_paise: int


@dataclass
class DiscountApplication:
    order_id: int
    discount_code_id: int | None
    amount_deducted_paise: int


@dataclass
class Order:
    id: int
    customer_id: int | None
    created_at: datetime
    customer_order_sequence_number: int | None
    status: OrderStatus
    financial_status: FinancialStatus
    fulfillment_status: FulfillmentStatus
    payment_method: PaymentMethod
    cod_fee_paise: int
    channel: str
    device: Device
    shipping_pincode: str
    shipping_tier: str
    is_gift: bool
    line_items: list[LineItem]
    discount_applications: list[DiscountApplication]
    subtotal_paise: int
    discount_total_paise: int
    prepaid_discount_paise: int
    tax_total_paise: int
    shipping_total_paise: int
    total_paise: int
    cancel_reason: str | None


@dataclass
class Transaction:
    id: int
    order_id: int
    kind: TransactionKind
    status: TransactionStatus
    amount_paise: int
    processed_at: datetime


@dataclass
class Fulfillment:
    id: int
    order_id: int
    location_id: int
    status: FulfillmentEventStatus
    line_item_ids: list[int]
    shipped_at: datetime | None
    delivered_at: datetime | None


@dataclass
class Refund:
    id: int
    order_id: int
    created_at: datetime
    refund_line_items: list[RefundLineItem]
    refund_amount_paise: int
    is_rto: bool
    restocked: bool
