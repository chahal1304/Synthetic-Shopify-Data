"""Fulfillment location builder."""

from __future__ import annotations

from models import Location


def build_locations(count: int = 3) -> list[Location]:
    if count not in (2, 3):
        raise ValueError("Phase 2 supports 2 or 3 fulfillment locations.")

    locations = [
        Location(id=1, name="Bengaluru Fulfillment Centre", city="Bengaluru", is_primary=True),
        Location(id=2, name="Delhi NCR Fulfillment Centre", city="Gurugram", is_primary=False),
        Location(id=3, name="Mumbai Fulfillment Centre", city="Mumbai", is_primary=False),
    ]
    return locations[:count]
