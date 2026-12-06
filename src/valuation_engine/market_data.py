"""Multi-regime fixed-income market data generator & CSV/JSON loader."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.valuation_engine.conventions import (
    LIQUIDITY_TIERS,
    RATING_ORDER,
    SENIORITY_ORDER,
    VALID_DAY_COUNTS,
    BondSpec,
    YieldCurve,
    price_from_spread,
)

SECTORS = ("Financials", "Energy", "Utilities", "Industrials", "Tech", "Healthcare", "Infra")

RATING_BASE_SPREAD_BPS: Dict[str, float] = {
    "AAA": 35.0,
    "AA": 65.0,
    "A": 105.0,
    "BBB": 175.0,
    "BB": 320.0,
    "B": 520.0,
    "CCC": 880.0,
}

SECTOR_PREMIUM_BPS: Dict[str, float] = {
    "Utilities": -8.0,
    "Tech": 6.0,
    "Healthcare": 10.0,
    "Financials": 18.0,
    "Industrials": 22.0,
    "Energy": 34.0,
    "Infra": 42.0,
}

SENIORITY_ADJ_BPS: Dict[str, float] = {
    "Senior_Secured": -22.0,
    "Senior_Unsecured": 0.0,
    "Subordinated": 75.0,
}

LIQUIDITY_BASE_BPS: Dict[str, float] = {
    "Liquid": 5.0,
    "Semi_Liquid": 38.0,
    "Illiquid": 95.0,
}


def generate_synthetic_market(
    n_bonds: int = 1200,
    seed: int = 42,
    valuation_date: date = date(2026, 6, 15),
    stress_spread_shock_bps: float = 0.0,
    stress_volatility_mult: float = 1.0,
) -> Tuple[pd.DataFrame, YieldCurve]:
    """Generate a realistic fixed-income dataset with heteroscedastic illiquidity uncertainty."""
    rng = np.random.default_rng(seed)
    curve = YieldCurve(
        beta0=0.068 + stress_spread_shock_bps * 1e-5,
        beta1=-0.014,
        beta2=0.010,
        tau=2.2,
    )

    ratings = rng.choice(RATING_ORDER, size=n_bonds, p=[0.08, 0.14, 0.22, 0.26, 0.15, 0.10, 0.05])
    sectors = rng.choice(SECTORS, size=n_bonds)
    seniorities = rng.choice(SENIORITY_ORDER, size=n_bonds, p=[0.28, 0.54, 0.18])
    liq_tiers = rng.choice(LIQUIDITY_TIERS, size=n_bonds, p=[0.35, 0.30, 0.35])
    day_counts = rng.choice(VALID_DAY_COUNTS, size=n_bonds, p=[0.35, 0.15, 0.30, 0.20])
    coupon_freqs = rng.choice([0, 1, 2, 4], size=n_bonds, p=[0.08, 0.22, 0.55, 0.15])

    rows = []
    for i in range(n_bonds):
        liq = str(liq_tiers[i])
        rating = str(ratings[i])
        sector = str(sectors[i])
        seniority = str(seniorities[i])
        freq = int(coupon_freqs[i])
        dc = str(day_counts[i])

        # Illiquid instruments tend to be smaller issue sizes and have stale prints
        if liq == "Liquid":
            issue_size = float(rng.lognormal(mean=np.log(2500.0), sigma=0.45))
            staleness = float(rng.exponential(scale=1.5))
        elif liq == "Semi_Liquid":
            issue_size = float(rng.lognormal(mean=np.log(700.0), sigma=0.55))
            staleness = float(rng.exponential(scale=18.0) + 2.0)
        else:
            issue_size = float(rng.lognormal(mean=np.log(180.0), sigma=0.65))
            staleness = float(rng.exponential(scale=65.0) + 10.0)

        ttm_years = float(rng.uniform(0.6, 18.0))
        age_years = float(rng.uniform(0.3, 6.0))
        issue_dt = valuation_date - timedelta(days=int(round(age_years * 365)))
        mat_dt = valuation_date + timedelta(days=max(int(round(ttm_years * 365)), 90))

        callable_flag = bool(rng.random() < (0.35 if rating in ("BB", "B", "CCC") else 0.18))
        base_cpn = curve.zero_rate(ttm_years) + RATING_BASE_SPREAD_BPS[rating] / 10000.0
        coupon_rate = 0.0 if freq == 0 else float(np.clip(base_cpn + rng.normal(0.0, 0.008), 0.02, 0.16))

        bond = BondSpec(
            bond_id=f"YUBI-{i:05d}",
            face_value=100.0,
            coupon_rate=round(coupon_rate, 5),
            coupon_freq=freq,
            issue_date=issue_dt,
            maturity_date=mat_dt,
            day_count=dc,
            rating=rating,
            sector=sector,
            seniority=seniority,
            liquidity_tier=liq,
            callable=callable_flag,
            issue_size_cr=round(issue_size, 2),
            days_since_last_trade=round(staleness, 2),
        )

        # Structural credit + illiquidity spread model (smooth nonlinear interactions)
        rating_idx = RATING_ORDER.index(rating)
        size_illiquidity = 35.0 / np.sqrt(max(issue_size / 100.0, 0.2))
        staleness_term = 0.55 * np.sqrt(staleness) * (1.0 + 0.15 * rating_idx)
        term_slope = (14.0 + 6.0 * rating_idx) * np.log1p(ttm_years)
        callable_oas = (18.0 + 5.0 * rating_idx) if callable_flag else 0.0
        sub_interaction = SENIORITY_ADJ_BPS[seniority] * (1.0 + 0.12 * rating_idx)

        true_mean_spread = (
            RATING_BASE_SPREAD_BPS[rating]
            + SECTOR_PREMIUM_BPS[sector]
            + sub_interaction
            + LIQUIDITY_BASE_BPS[liq]
            + size_illiquidity
            + staleness_term
            + term_slope
            + callable_oas
            + stress_spread_shock_bps
        )

        # Heteroscedastic spread dispersion (aleatoric + microstructure staleness uncertainty)
        sigma_bps = (
            6.0
            + 3.8 * (rating_idx ** 1.35)
            + (0.0 if liq == "Liquid" else (12.0 if liq == "Semi_Liquid" else 28.0))
            + 1.9 * np.sqrt(staleness)
            + (9.0 if callable_flag else 0.0)
        ) * stress_volatility_mult

        # Mild heavy-tail Student-t noise (df=6) to test finite-sample conformal coverage
        eps = float(rng.standard_t(df=6) * (sigma_bps / np.sqrt(6.0 / 4.0)))
        observed_spread_bps = float(max(true_mean_spread + eps, 5.0))

        pricing = price_from_spread(bond, valuation_date, curve, observed_spread_bps)
        clean_oracle = price_from_spread(bond, valuation_date, curve, true_mean_spread).clean_price

        # Temporal order index simulates arrival time for out-of-time split testing
        trade_seq = i

        rows.append(
            {
                "bond_id": bond.bond_id,
                "trade_seq": trade_seq,
                "face_value": bond.face_value,
                "coupon_rate": bond.coupon_rate,
                "coupon_freq": bond.coupon_freq,
                "issue_date": bond.issue_date.isoformat(),
                "maturity_date": bond.maturity_date.isoformat(),
                "day_count": bond.day_count,
                "rating": bond.rating,
                "sector": bond.sector,
                "seniority": bond.seniority,
                "liquidity_tier": bond.liquidity_tier,
                "callable": int(bond.callable),
                "issue_size_cr": bond.issue_size_cr,
                "days_since_last_trade": bond.days_since_last_trade,
                "ttm_years": round(pricing.time_to_maturity, 4),
                "modified_duration": round(pricing.modified_duration, 4),
                "dv01": round(pricing.dv01, 5),
                "accrued_interest": round(pricing.accrued_interest, 4),
                "observed_spread_bps": round(observed_spread_bps, 4),
                "latent_fair_spread_bps": round(true_mean_spread, 4),
                "observed_clean_price": round(pricing.clean_price, 4),
                "latent_fair_clean_price": round(clean_oracle, 4),
                "latent_sigma_bps": round(sigma_bps, 4),
            }
        )

    return pd.DataFrame(rows), curve


def row_to_bond_spec(row: pd.Series) -> BondSpec:
    """Convert a DataFrame row into a validated BondSpec."""
    return BondSpec(
        bond_id=str(row["bond_id"]),
        face_value=float(row["face_value"]),
        coupon_rate=float(row["coupon_rate"]),
        coupon_freq=int(row["coupon_freq"]),
        issue_date=date.fromisoformat(str(row["issue_date"])),
        maturity_date=date.fromisoformat(str(row["maturity_date"])),
        day_count=str(row["day_count"]),
        rating=str(row["rating"]),
        sector=str(row["sector"]),
        seniority=str(row["seniority"]),
        liquidity_tier=str(row["liquidity_tier"]),
        callable=bool(int(row["callable"])),
        issue_size_cr=float(row["issue_size_cr"]),
        days_since_last_trade=float(row["days_since_last_trade"]),
    )
