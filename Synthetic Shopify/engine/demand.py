"""Daily demand multiplier for Phase 3."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import config


@dataclass
class DemandDay:
    date: datetime
    trend: float
    weekday: float
    festival: float
    salary: float
    marketing_multiplier: float
    noise: float
    multiplier: float
    is_weekend: bool
    is_festival_window: bool
    is_salary_window: bool


def build_daily_demand(rng) -> list[DemandDay]:
    days = _date_range()
    demand_days: list[DemandDay] = []

    for day_index, day in enumerate(days):
        trend = 1.045 ** (day_index / 30.0)
        is_weekend = day.weekday() >= 5
        weekday = 1.24 if is_weekend else 1.0
        festival, is_festival = _festival_multiplier(day)
        salary = 1.16 if _is_salary_window(day) else 1.0
        marketing_multiplier = 1.0
        noise = float(rng.lognormal(mean=0.0, sigma=0.055))
        multiplier = trend * weekday * festival * salary * marketing_multiplier * noise
        demand_days.append(
            DemandDay(
                date=day,
                trend=trend,
                weekday=weekday,
                festival=festival,
                salary=salary,
                marketing_multiplier=marketing_multiplier,
                noise=noise,
                multiplier=multiplier,
                is_weekend=is_weekend,
                is_festival_window=is_festival,
                is_salary_window=salary > 1.0,
            )
        )

    return demand_days


def _date_range() -> list[datetime]:
    start = config.HISTORY_START.replace(hour=0, minute=0, second=0, microsecond=0)
    end = config.HISTORY_END.replace(hour=0, minute=0, second=0, microsecond=0)
    days = []
    current = start
    while current <= end:
        days.append(current)
        current += timedelta(days=1)
    return days


def _festival_multiplier(day: datetime) -> tuple[float, bool]:
    best_multiplier = 1.0
    in_window = False
    windows = list(config.FESTIVAL_CALENDAR) + list(config.END_OF_SEASON_SALE_WINDOWS)

    for window in windows:
        starts_at = window["starts_at"].replace(hour=0, minute=0, second=0, microsecond=0)
        ends_at = window["ends_at"].replace(hour=0, minute=0, second=0, microsecond=0)
        if starts_at <= day <= ends_at:
            in_window = True
            peak_at = window.get("peak_at", starts_at + (ends_at - starts_at) / 2)
            peak_at = peak_at.replace(hour=0, minute=0, second=0, microsecond=0)
            total_span = max((ends_at - starts_at).days, 1)
            distance_from_peak = abs((day - peak_at).days)
            closeness = max(0.0, 1.0 - distance_from_peak / max(total_span / 2, 1))
            window_multiplier = 1.25 + 0.75 * closeness
            if "sale" in window["name"].lower():
                window_multiplier += 0.20
            best_multiplier = max(best_multiplier, window_multiplier)

    return best_multiplier, in_window


def _is_salary_window(day: datetime) -> bool:
    return (
        day.day in config.SALARY_CYCLE["month_start_uplift_days"]
        or day.day in config.SALARY_CYCLE["month_end_uplift_days"]
    )
