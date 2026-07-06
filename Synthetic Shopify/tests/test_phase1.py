from __future__ import annotations

import unittest
from dataclasses import is_dataclass
from datetime import datetime

import config
from models import (
    Checkout,
    Collection,
    Customer,
    DiscountApplication,
    DiscountCode,
    Fulfillment,
    InventoryRecord,
    LineItem,
    Location,
    Order,
    Product,
    Refund,
    Transaction,
    Variant,
)


class Phase1CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2025, 1, 1, tzinfo=config.TIMEZONE)

    def test_config_imports_with_expected_constants(self) -> None:
        self.assertEqual(config.CURRENCY, "INR")
        self.assertEqual(config.MONEY_UNIT, "paise")
        self.assertEqual(config.TIMEZONE_NAME, "Asia/Kolkata")
        self.assertIsNotNone(config.HISTORY_START.tzinfo)
        self.assertIsNotNone(config.HISTORY_END.tzinfo)
        self.assertLess(config.HISTORY_START, config.HISTORY_END)
        self.assertEqual(set(config.SEGMENTS), set(config.SEGMENT_PARAMETERS))
        self.assertEqual(set(config.GEO_TIERS), set(config.GEO_TIER_PARAMETERS))
        self.assertGreaterEqual(config.TARGET_CUSTOMERS, config.MIN_CUSTOMERS)

    def test_every_canonical_entity_is_a_dataclass(self) -> None:
        for cls in (
            Customer,
            Product,
            Variant,
            Location,
            InventoryRecord,
            Collection,
            DiscountCode,
            Checkout,
            Order,
            LineItem,
            DiscountApplication,
            Transaction,
            Fulfillment,
            Refund,
        ):
            self.assertTrue(is_dataclass(cls), cls.__name__)

    def test_can_instantiate_one_dummy_instance_of_every_entity(self) -> None:
        customer = Customer(
            id=1,
            created_at=self.now,
            first_name="Asha",
            last_name="Rao",
            email="asha@example.com",
            phone=None,
            segment="mainstream",
            geo_tier="Tier1",
            pincode="560001",
            city="Bengaluru",
            latent_purchase_rate_lambda=0.04,
            latent_dropout_prob=0.12,
            acquisition_channel="organic",
            acquisition_utm=None,
            acquisition_product_id=None,
            contactable=True,
            duplicate_of_customer_id=None,
        )
        product = Product(
            id=1,
            title="Everyday Cotton Tee",
            category="tops",
            launch_date=self.now,
            lifecycle_type="evergreen",
            popularity_weight=1.0,
            predecessor_product_id=None,
        )
        variant = Variant(
            id=1,
            product_id=product.id,
            size="M",
            colour="Navy",
            sku="TOP-TEE-NVY-M",
            base_price_paise=99_900,
            compare_at_price_paise=129_900,
            cogs_paise=35_000,
            weight_grams=240,
        )
        location = Location(id=1, name="Primary FC", city="Bengaluru", is_primary=True)
        inventory = InventoryRecord(
            variant_id=variant.id,
            location_id=location.id,
            opening_stock=100,
            current_available=100,
            reorder_point=20,
            replenishment_log=[],
            returned_and_restocked_log=[],
            shrinkage_log=[],
            manual_adjustment_log=[],
            stockout_windows=[],
        )
        collection = Collection(id=1, title="Essentials", member_product_ids=[product.id])
        discount_code = DiscountCode(
            id=1,
            code="WELCOME10",
            value_type="percent",
            value=1_000,
            starts_at=self.now,
            ends_at=self.now,
            is_randomized_holdout_arm=False,
            target_segment="mainstream",
        )
        checkout = Checkout(
            id=1,
            customer_id=customer.id,
            created_at=self.now,
            completed_at=self.now,
            email=customer.email,
            line_items=[(variant.id, 1)],
            discount_code_id=discount_code.id,
            subtotal_paise=99_900,
            discount_total_paise=9_990,
            shipping_pincode="560001",
            payment_method_intent="prepaid",
            abandoned_reason=None,
            resulting_order_id=1,
        )
        line_item = LineItem(
            id=1,
            order_id=1,
            variant_id=variant.id,
            quantity=1,
            unit_price_paise=99_900,
            discount_allocated_paise=9_990,
            tax_allocated_paise=16_184,
        )
        discount_application = DiscountApplication(
            order_id=1,
            discount_code_id=discount_code.id,
            amount_deducted_paise=9_990,
        )
        order = Order(
            id=1,
            customer_id=customer.id,
            created_at=self.now,
            customer_order_sequence_number=1,
            status="closed",
            financial_status="paid",
            fulfillment_status="fulfilled",
            payment_method="prepaid",
            cod_fee_paise=0,
            channel="online_store",
            device="mobile",
            shipping_pincode="560001",
            shipping_tier="standard",
            is_gift=False,
            line_items=[line_item],
            discount_applications=[discount_application],
            subtotal_paise=99_900,
            discount_total_paise=9_990,
            prepaid_discount_paise=0,
            tax_total_paise=16_184,
            shipping_total_paise=0,
            total_paise=106_094,
            cancel_reason=None,
        )
        transaction = Transaction(
            id=1,
            order_id=order.id,
            kind="sale",
            status="success",
            amount_paise=order.total_paise,
            processed_at=self.now,
        )
        fulfillment = Fulfillment(
            id=1,
            order_id=order.id,
            location_id=location.id,
            status="fulfilled",
            line_item_ids=[line_item.id],
            shipped_at=self.now,
            delivered_at=self.now,
        )
        refund = Refund(
            id=1,
            order_id=order.id,
            created_at=self.now,
            refund_line_items=[(line_item.id, 1, "return")],
            refund_amount_paise=50_000,
            is_rto=False,
            restocked=True,
        )

        self.assertEqual(customer.id, 1)
        self.assertEqual(inventory.current_available, 100)
        self.assertEqual(collection.member_product_ids, [1])
        self.assertEqual(checkout.resulting_order_id, order.id)
        self.assertEqual(transaction.amount_paise, order.total_paise)
        self.assertEqual(fulfillment.line_item_ids, [line_item.id])
        self.assertEqual(refund.refund_line_items[0][2], "return")


if __name__ == "__main__":
    unittest.main()
