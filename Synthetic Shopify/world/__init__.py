"""World builders package."""

from __future__ import annotations

from dataclasses import dataclass

from models import Collection, Customer, InventoryRecord, Location, Product, Variant


@dataclass
class WorldData:
    customers: list[Customer]
    products: list[Product]
    variants: list[Variant]
    locations: list[Location]
    inventory_records: list[InventoryRecord]
    collections: list[Collection]
