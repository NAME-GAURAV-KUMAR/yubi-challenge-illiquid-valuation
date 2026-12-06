"""Deterministic fixed-income day-count conventions, cash-flow schedules, and spread-price mapping."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq

VALID_DAY_COUNTS = ("30/360", "ACT/360", "ACT/365", "ACT/ACT")
RATING_ORDER = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
SENIORITY_ORDER = ("Senior_Secured", "Senior_Unsecured", "Subordinated")
LIQUIDITY_TIERS = ("Liquid", "Semi_Liquid", "Illiquid")


@dataclass(frozen=True)
class BondSpec:
    """Immutable term-sheet specification for a fixed-income instrument."""

    bond_id: str
    face_value: float
    coupon_rate: float
    coupon_freq: int
    issue_date: date
    maturity_date: date
    day_count: str
    rating: str
    sector: str
    seniority: str
    liquidity_tier: str
    callable: bool = False
    issue_size_cr: float = 500.0
    days_since_last_trade: float = 5.0

    def validate(self, valuation_date: date) -> None:
        """Enforce structural and financial invariants on bond term-sheet fields."""
        if self.face_value <= 0 or not np.isfinite(self.face_value):
            raise ValueError(f"{self.bond_id}: face_value must be positive and finite")
        if self.coupon_rate < 0 or self.coupon_rate > 1.0 or not np.isfinite(self.coupon_rate):
            raise ValueError(f"{self.bond_id}: coupon_rate must be in [0, 1]")
        if self.coupon_freq not in (0, 1, 2, 4):
            raise ValueError(f"{self.bond_id}: coupon_freq must be one of (0, 1, 2, 4)")
        if self.day_count not in VALID_DAY_COUNTS:
            raise ValueError(f"{self.bond_id}: invalid day_count '{self.day_count}'")
        if self.maturity_date <= valuation_date:
            raise ValueError(f"{self.bond_id}: maturity_date must be strictly after valuation_date")
        if self.issue_date >= self.maturity_date:
            raise ValueError(f"{self.bond_id}: issue_date must precede maturity_date")
        if self.issue_size_cr <= 0 or not np.isfinite(self.issue_size_cr):
            raise ValueError(f"{self.bond_id}: issue_size_cr must be positive")
        if self.days_since_last_trade < 0 or not np.isfinite(self.days_since_last_trade):
            raise ValueError(f"{self.bond_id}: days_since_last_trade must be non-negative")


@dataclass(frozen=True)
class YieldCurve:
    """Nelson-Siegel sovereign benchmark zero-rate curve."""

    beta0: float = 0.068
    beta1: float = -0.014
    beta2: float = 0.010
    tau: float = 2.2

    def zero_rate(self, t_years: float) -> float:
        """Compute annualized benchmark zero rate at maturity t_years."""
        t = max(float(t_years), 1e-4)
        x = t / self.tau
        factor = (1.0 - np.exp(-x)) / x
        return float(self.beta0 + self.beta1 * factor + self.beta2 * (factor - np.exp(-x)))


@dataclass(frozen=True)
class PricingOutput:
    """Deterministic valuation metrics for a bond at a given spread."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    modified_duration: float
    dv01: float
    ytm: float
    time_to_maturity: float
    total_undiscounted_cf: float


def _is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def _add_months(dt: date, months: int) -> date:
    """Shift a date by signed months, clamping to month-end if needed."""
    total_months = dt.year * 12 + (dt.month - 1) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(dt.day, max_day))


def year_fraction(start_date: date, end_date: date, convention: str) -> float:
    """Compute exact year fraction between two dates under ISDA/bond conventions."""
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")
    if start_date == end_date:
        return 0.0
    if convention not in VALID_DAY_COUNTS:
        raise ValueError(f"Unsupported day-count convention: {convention}")

    if convention == "30/360":
        d1 = min(start_date.day, 30)
        d2 = 30 if (end_date.day == 31 and d1 == 30) else end_date.day
        days = (
            360 * (end_date.year - start_date.year)
            + 30 * (end_date.month - start_date.month)
            + (d2 - d1)
        )
        return days / 360.0

    actual_days = (end_date - start_date).days
    if convention == "ACT/360":
        return actual_days / 360.0
    if convention == "ACT/365":
        return actual_days / 365.0

    # ACT/ACT (ISDA) splits spans across calendar years by each year's actual length
    if start_date.year == end_date.year:
        denom = 366.0 if _is_leap_year(start_date.year) else 365.0
        return actual_days / denom

    acc = 0.0
    year_end = date(start_date.year + 1, 1, 1)
    denom_start = 366.0 if _is_leap_year(start_date.year) else 365.0
    acc += (year_end - start_date).days / denom_start

    for yr in range(start_date.year + 1, end_date.year):
        acc += 1.0  # full year divides cleanly by its own day count

    year_begin = date(end_date.year, 1, 1)
    denom_end = 366.0 if _is_leap_year(end_date.year) else 365.0
    acc += (end_date - year_begin).days / denom_end
    return acc


def generate_cashflows(
    bond: BondSpec, valuation_date: date
) -> Tuple[List[Tuple[date, float, float]], float]:
    """Build future (date, time_years, amount) schedule and accrued interest."""
    bond.validate(valuation_date)
    effective_start = max(bond.issue_date, valuation_date)

    if bond.coupon_freq == 0 or bond.coupon_rate == 0.0:
        t_mat = year_fraction(effective_start, bond.maturity_date, bond.day_count)
        return [(bond.maturity_date, max(t_mat, 1e-6), bond.face_value)], 0.0

    step_months = 12 // bond.coupon_freq
    schedule_dates: List[date] = []
    k = 0
    while True:
        cpn_date = _add_months(bond.maturity_date, -k * step_months)
        schedule_dates.append(cpn_date)
        if cpn_date <= effective_start or cpn_date <= bond.issue_date:
            break
        k += 1

    schedule_dates.sort()
    prev_cpn = bond.issue_date
    for dt in schedule_dates:
        if dt <= effective_start:
            prev_cpn = dt

    coupon_amt = bond.face_value * (bond.coupon_rate / bond.coupon_freq)
    if effective_start > prev_cpn:
        elapsed = year_fraction(prev_cpn, effective_start, bond.day_count)
        # Standard pro-rata accrued interest within the active coupon period
        next_cpns = [d for d in schedule_dates if d > effective_start]
        next_cpn = next_cpns[0] if next_cpns else bond.maturity_date
        full_span = max(year_fraction(prev_cpn, next_cpn, bond.day_count), 1e-6)
        accrued = coupon_amt * min(max(elapsed / full_span, 0.0), 1.0)
    else:
        accrued = 0.0

    cashflows: List[Tuple[date, float, float]] = []
    future_dates = [d for d in schedule_dates if d > effective_start]
    for idx, dt in enumerate(future_dates):
        t = max(year_fraction(effective_start, dt, bond.day_count), 1e-6)
        amt = coupon_amt + (bond.face_value if idx == len(future_dates) - 1 else 0.0)
        cashflows.append((dt, t, amt))

    return cashflows, float(accrued)


def price_from_spread(
    bond: BondSpec,
    valuation_date: date,
    curve: YieldCurve,
    spread_bps: float,
) -> PricingOutput:
    """Price bond deterministically from benchmark zero curve + credit/liquidity spread (bps)."""
    cashflows, accrued = generate_cashflows(bond, valuation_date)
    compounding_freq = max(bond.coupon_freq, 2)
    spread_dec = float(spread_bps) / 10000.0

    pv = 0.0
    weighted_t = 0.0
    total_cf = 0.0
    effective_rates: List[float] = []

    for _, t, cf in cashflows:
        r_bench = curve.zero_rate(t)
        y = max(r_bench + spread_dec, -0.05)  # floor above -5% to keep (1 + y/m) strictly positive
        df = (1.0 + y / compounding_freq) ** (-compounding_freq * t)
        pv_cf = cf * df
        pv += pv_cf
        weighted_t += t * pv_cf
        total_cf += cf
        effective_rates.append(y)

    dirty_price = float(pv)
    clean_price = float(dirty_price - accrued)
    t_mat = cashflows[-1][1]

    # Exact central-difference DV01 and modified duration in spread space
    eps_bps = 1.0
    pv_up = _dirty_pv_only(cashflows, curve, spread_bps + eps_bps, compounding_freq)
    pv_dn = _dirty_pv_only(cashflows, curve, spread_bps - eps_bps, compounding_freq)
    dv01 = float((pv_dn - pv_up) / (2.0 * eps_bps))
    mod_dur = float((dv01 * 10000.0) / max(dirty_price, 1e-8))
    ytm = float(effective_rates[-1])

    return PricingOutput(
        clean_price=clean_price,
        dirty_price=dirty_price,
        accrued_interest=accrued,
        modified_duration=mod_dur,
        dv01=dv01,
        ytm=ytm,
        time_to_maturity=t_mat,
        total_undiscounted_cf=float(total_cf),
    )


def _dirty_pv_only(
    cashflows: List[Tuple[date, float, float]],
    curve: YieldCurve,
    spread_bps: float,
    compounding_freq: int,
) -> float:
    spread_dec = float(spread_bps) / 10000.0
    pv = 0.0
    for _, t, cf in cashflows:
        y = max(curve.zero_rate(t) + spread_dec, -0.05)
        pv += cf * ((1.0 + y / compounding_freq) ** (-compounding_freq * t))
    return float(pv)


def spread_from_price(
    bond: BondSpec,
    valuation_date: date,
    curve: YieldCurve,
    clean_price: float,
) -> float:
    """Invert clean market price to implied spread (bps) over benchmark curve via Brent's method."""
    cashflows, accrued = generate_cashflows(bond, valuation_date)
    compounding_freq = max(bond.coupon_freq, 2)
    target_dirty = float(clean_price) + accrued
    if target_dirty <= 0:
        raise ValueError(f"{bond.bond_id}: dirty price must be positive (got {target_dirty:.4f})")

    def obj(s_bps: float) -> float:
        return _dirty_pv_only(cashflows, curve, s_bps, compounding_freq) - target_dirty

    low_bps, high_bps = -400.0, 15000.0
    f_low, f_high = obj(low_bps), obj(high_bps)
    if f_low < 0 or f_high > 0:
        raise ValueError(
            f"{bond.bond_id}: clean_price={clean_price:.4f} falls outside valid spread bracket "
            f"[{low_bps}, {high_bps}] bps"
        )
    return float(brentq(obj, low_bps, high_bps, xtol=1e-8, maxiter=100))
