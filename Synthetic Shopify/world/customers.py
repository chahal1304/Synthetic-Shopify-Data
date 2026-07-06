"""Customer population builder."""

from __future__ import annotations

from datetime import timedelta

import config
from models import Customer


FIRST_NAMES = (
    "Aarav",
    "Aditi",
    "Aisha",
    "Ananya",
    "Arjun",
    "Diya",
    "Ishaan",
    "Kabir",
    "Meera",
    "Neha",
    "Priya",
    "Rahul",
    "Riya",
    "Saanvi",
    "Vihaan",
    "Zara",
)
LAST_NAMES = (
    "Agarwal",
    "Bansal",
    "Chopra",
    "Gupta",
    "Iyer",
    "Jain",
    "Kapoor",
    "Khan",
    "Mehta",
    "Nair",
    "Patel",
    "Rao",
    "Reddy",
    "Shah",
    "Singh",
    "Verma",
)

GEO_LOCATIONS = {
    "Tier1": (
        ("Bengaluru", "560001"),
        ("Delhi", "110001"),
        ("Mumbai", "400001"),
        ("Hyderabad", "500001"),
        ("Pune", "411001"),
        ("Chennai", "600001"),
    ),
    "Tier2": (
        ("Jaipur", "302001"),
        ("Lucknow", "226001"),
        ("Indore", "452001"),
        ("Kochi", "682001"),
        ("Coimbatore", "641001"),
        ("Nagpur", "440001"),
    ),
    "Tier3": (
        ("Ajmer", "305001"),
        ("Mysuru", "570001"),
        ("Udaipur", "313001"),
        ("Bareilly", "243001"),
        ("Jalandhar", "144001"),
        ("Guntur", "522001"),
    ),
}


def _weighted_choice(rng, labels: tuple[str, ...], probabilities: list[float]) -> str:
    return str(rng.choice(labels, p=probabilities))


def _acquisition_day_probabilities() -> list[float]:
    total_days = (config.HISTORY_END.date() - config.HISTORY_START.date()).days + 1
    growth_weights = [1.04 ** (day / 30.0) for day in range(total_days)]
    total_weight = sum(growth_weights)
    return [weight / total_weight for weight in growth_weights]


def _random_created_at(rng, day_probabilities: list[float]) -> object:
    selected_day = int(rng.choice(range(len(day_probabilities)), p=day_probabilities))
    selected_second = int(rng.integers(0, 24 * 60 * 60))
    return config.HISTORY_START + timedelta(days=selected_day, seconds=selected_second)


def _email_for(first_name: str, last_name: str, customer_id: int) -> str:
    return f"{first_name}.{last_name}.{customer_id}@example.com".lower()


def _phone_for(rng) -> str:
    return f"+91{int(rng.integers(6000000000, 9999999999))}"


def build_customers(rng, count: int = config.TARGET_CUSTOMERS) -> list[Customer]:
    segments = config.SEGMENTS
    segment_probabilities = [
        config.SEGMENT_PARAMETERS[segment]["population_share"] for segment in segments
    ]
    geo_tiers = config.GEO_TIERS
    geo_probabilities = [
        config.GEO_TIER_PARAMETERS[geo_tier]["population_share"] for geo_tier in geo_tiers
    ]
    acquisition_day_probabilities = _acquisition_day_probabilities()

    customers: list[Customer] = []
    for customer_id in range(1, count + 1):
        segment = _weighted_choice(rng, segments, segment_probabilities)
        geo_tier = _weighted_choice(rng, geo_tiers, geo_probabilities)
        first_name = str(rng.choice(FIRST_NAMES))
        last_name = str(rng.choice(LAST_NAMES))
        city, pincode = GEO_LOCATIONS[geo_tier][int(rng.integers(0, len(GEO_LOCATIONS[geo_tier])))]
        params = config.SEGMENT_PARAMETERS[segment]
        email = None if rng.random() < 0.04 else _email_for(first_name, last_name, customer_id)
        phone = None if rng.random() < 0.20 else _phone_for(rng)

        customers.append(
            Customer(
                id=customer_id,
                created_at=_random_created_at(rng, acquisition_day_probabilities),
                first_name=first_name,
                last_name=last_name,
                email=email,
                phone=phone,
                segment=segment,
                geo_tier=geo_tier,
                pincode=pincode,
                city=city,
                latent_purchase_rate_lambda=float(
                    rng.gamma(
                        params["purchase_rate_gamma_shape"],
                        params["purchase_rate_gamma_scale"],
                    )
                ),
                latent_dropout_prob=float(
                    rng.beta(params["dropout_beta_a"], params["dropout_beta_b"])
                ),
                acquisition_channel=str(rng.choice(config.ACQUISITION_CHANNELS)),
                acquisition_utm=None,
                acquisition_product_id=None,
                contactable=email is not None or phone is not None,
                duplicate_of_customer_id=None,
            )
        )

    duplicate_count = max(1, round(count * 0.02))
    source_ids = rng.choice(range(1, count - duplicate_count + 1), size=duplicate_count, replace=False)
    for offset, source_id in enumerate(source_ids):
        duplicate_index = count - duplicate_count + offset
        source = customers[int(source_id) - 1]
        duplicate_id = duplicate_index + 1
        duplicate_email = f" {source.first_name}.{source.last_name}.{source.id}@EXAMPLE.COM "
        customers[duplicate_index] = Customer(
            id=duplicate_id,
            created_at=max(customers[duplicate_index].created_at, source.created_at + timedelta(days=1)),
            first_name=source.first_name,
            last_name=source.last_name,
            email=duplicate_email,
            phone=customers[duplicate_index].phone,
            segment=source.segment,
            geo_tier=source.geo_tier,
            pincode=source.pincode,
            city=source.city,
            latent_purchase_rate_lambda=source.latent_purchase_rate_lambda,
            latent_dropout_prob=source.latent_dropout_prob,
            acquisition_channel=customers[duplicate_index].acquisition_channel,
            acquisition_utm=customers[duplicate_index].acquisition_utm,
            acquisition_product_id=None,
            contactable=True,
            duplicate_of_customer_id=source.id,
        )

    return sorted(customers, key=lambda customer: customer.id)
