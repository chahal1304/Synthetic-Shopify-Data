"""Configuration constants for the synthetic D2C apparel dataset.

Phase 1 intentionally keeps this file declarative. Later phases should import
these constants and pass one RNG object explicitly through stochastic code.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo


SEED = 20260706

TIMEZONE_NAME = "Asia/Kolkata"
TIMEZONE = ZoneInfo(TIMEZONE_NAME)
CURRENCY = "INR"
MONEY_UNIT = "paise"
EXPORT_CSV = os.getenv("EXPORT_CSV", "").lower() in {"1", "true", "yes"}
OUTPUT_DIR = "out"

HISTORY_START = datetime(2025, 1, 1, 0, 0, 0, tzinfo=TIMEZONE)
HISTORY_END = datetime(2026, 6, 30, 23, 59, 59, tzinfo=TIMEZONE)

MIN_ORDERS = 25_000
MIN_CUSTOMERS = 8_000
TARGET_CUSTOMERS = 9_000
TARGET_PRODUCTS = 220
TARGET_VARIANTS = 500
TARGET_FULFILLMENT_LOCATIONS = 3

PRODUCT_COUNT_RANGE = (150, 300)
VARIANT_COUNT_RANGE = (300, 700)
FULFILLMENT_LOCATION_COUNT_RANGE = (2, 3)

FESTIVAL_CALENDAR = (
    {
        "name": "Republic Day 2025",
        "starts_at": datetime(2025, 1, 24, tzinfo=TIMEZONE),
        "peak_at": datetime(2025, 1, 26, tzinfo=TIMEZONE),
        "ends_at": datetime(2025, 1, 28, tzinfo=TIMEZONE),
    },
    {
        "name": "Holi 2025",
        "starts_at": datetime(2025, 3, 10, tzinfo=TIMEZONE),
        "peak_at": datetime(2025, 3, 14, tzinfo=TIMEZONE),
        "ends_at": datetime(2025, 3, 17, tzinfo=TIMEZONE),
    },
    {
        "name": "Raksha Bandhan 2025",
        "starts_at": datetime(2025, 8, 4, tzinfo=TIMEZONE),
        "peak_at": datetime(2025, 8, 9, tzinfo=TIMEZONE),
        "ends_at": datetime(2025, 8, 11, tzinfo=TIMEZONE),
    },
    {
        "name": "Independence Day 2025",
        "starts_at": datetime(2025, 8, 12, tzinfo=TIMEZONE),
        "peak_at": datetime(2025, 8, 15, tzinfo=TIMEZONE),
        "ends_at": datetime(2025, 8, 17, tzinfo=TIMEZONE),
    },
    {
        "name": "Diwali 2025",
        "starts_at": datetime(2025, 10, 13, tzinfo=TIMEZONE),
        "peak_at": datetime(2025, 10, 20, tzinfo=TIMEZONE),
        "ends_at": datetime(2025, 10, 24, tzinfo=TIMEZONE),
    },
    {
        "name": "Republic Day 2026",
        "starts_at": datetime(2026, 1, 24, tzinfo=TIMEZONE),
        "peak_at": datetime(2026, 1, 26, tzinfo=TIMEZONE),
        "ends_at": datetime(2026, 1, 28, tzinfo=TIMEZONE),
    },
    {
        "name": "Holi 2026",
        "starts_at": datetime(2026, 2, 28, tzinfo=TIMEZONE),
        "peak_at": datetime(2026, 3, 4, tzinfo=TIMEZONE),
        "ends_at": datetime(2026, 3, 7, tzinfo=TIMEZONE),
    },
)

END_OF_SEASON_SALE_WINDOWS = (
    {
        "name": "Winter End of Season Sale",
        "starts_at": datetime(2025, 12, 20, tzinfo=TIMEZONE),
        "ends_at": datetime(2026, 1, 5, 23, 59, 59, tzinfo=TIMEZONE),
    },
)

SALARY_CYCLE = {
    "month_start_uplift_days": (1, 2, 3, 4, 5),
    "month_end_uplift_days": (28, 29, 30, 31),
}

SEGMENTS = ("premium", "mainstream", "budget", "discount_hunter", "gifter")
GEO_TIERS = ("Tier1", "Tier2", "Tier3")

SEGMENT_PARAMETERS = {
    "premium": {
        "population_share": 0.14,
        "aov_multiplier": 1.55,
        "price_sensitivity": 0.45,
        "discount_responsiveness": 0.15,
        "purchase_rate_gamma_shape": 1.6,
        "purchase_rate_gamma_scale": 0.018,
        "dropout_beta_a": 1.2,
        "dropout_beta_b": 9.0,
    },
    "mainstream": {
        "population_share": 0.42,
        "aov_multiplier": 1.0,
        "price_sensitivity": 0.85,
        "discount_responsiveness": 0.5,
        "purchase_rate_gamma_shape": 1.8,
        "purchase_rate_gamma_scale": 0.020,
        "dropout_beta_a": 1.7,
        "dropout_beta_b": 7.5,
    },
    "budget": {
        "population_share": 0.20,
        "aov_multiplier": 0.72,
        "price_sensitivity": 1.25,
        "discount_responsiveness": 0.7,
        "purchase_rate_gamma_shape": 1.4,
        "purchase_rate_gamma_scale": 0.019,
        "dropout_beta_a": 2.4,
        "dropout_beta_b": 6.0,
    },
    "discount_hunter": {
        "population_share": 0.16,
        "aov_multiplier": 0.82,
        "price_sensitivity": 1.35,
        "discount_responsiveness": 1.25,
        "purchase_rate_gamma_shape": 2.2,
        "purchase_rate_gamma_scale": 0.023,
        "dropout_beta_a": 2.0,
        "dropout_beta_b": 7.0,
    },
    "gifter": {
        "population_share": 0.08,
        "aov_multiplier": 1.25,
        "price_sensitivity": 0.75,
        "discount_responsiveness": 0.45,
        "purchase_rate_gamma_shape": 1.2,
        "purchase_rate_gamma_scale": 0.017,
        "dropout_beta_a": 1.8,
        "dropout_beta_b": 6.8,
    },
}

GEO_TIER_PARAMETERS = {
    "Tier1": {
        "population_share": 0.38,
        "aov_multiplier": 1.18,
        "cod_share": 0.45,
        "rto_rate_among_cod": 0.08,
    },
    "Tier2": {
        "population_share": 0.36,
        "aov_multiplier": 0.96,
        "cod_share": 0.62,
        "rto_rate_among_cod": 0.13,
    },
    "Tier3": {
        "population_share": 0.26,
        "aov_multiplier": 0.82,
        "cod_share": 0.72,
        "rto_rate_among_cod": 0.18,
    },
}

ACQUISITION_CHANNELS = (
    "organic",
    "paid_social",
    "search",
    "marketplace",
    "referral",
    "email",
)


def create_rng(seed: int = SEED) -> Any:
    """Return the single NumPy Generator that an entrypoint should pass around."""
    import numpy as np

    return np.random.default_rng(seed)
