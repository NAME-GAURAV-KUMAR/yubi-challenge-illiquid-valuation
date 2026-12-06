"""Unit and invariant tests for fixed-income day-count, cash-flow, and spread-price math."""

import unittest
from datetime import date

from src.valuation_engine.conventions import (
    BondSpec,
    YieldCurve,
    price_from_spread,
    spread_from_price,
    year_fraction,
)


class TestConventionsAndPricing(unittest.TestCase):
    def setUp(self) -> None:
        self.val_date = date(2026, 6, 15)
        self.curve = YieldCurve(beta0=0.065, beta1=-0.01, beta2=0.008, tau=2.0)
        self.sample_bond = BondSpec(
            bond_id="TEST-001",
            face_value=100.0,
            coupon_rate=0.08,
            coupon_freq=2,
            issue_date=date(2023, 6, 15),
            maturity_date=date(2031, 6, 15),
            day_count="30/360",
            rating="BBB",
            sector="Financials",
            seniority="Senior_Unsecured",
            liquidity_tier="Illiquid",
            callable=False,
            issue_size_cr=250.0,
            days_since_last_trade=45.0,
        )

    def test_day_count_conventions(self) -> None:
        self.assertAlmostEqual(year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT"), 1.0, places=9)
        self.assertAlmostEqual(year_fraction(date(2026, 1, 1), date(2026, 7, 1), "30/360"), 0.5, places=9)
        self.assertAlmostEqual(year_fraction(date(2026, 1, 1), date(2026, 1, 31), "ACT/360"), 30.0 / 360.0, places=9)
        self.assertAlmostEqual(year_fraction(date(2026, 1, 1), date(2026, 1, 31), "ACT/365"), 30.0 / 365.0, places=9)

    def test_spread_price_round_trip_parity(self) -> None:
        for spread_bps in (0.0, 75.5, 240.25, 850.0):
            out = price_from_spread(self.sample_bond, self.val_date, self.curve, spread_bps)
            recovered = spread_from_price(self.sample_bond, self.val_date, self.curve, out.clean_price)
            self.assertAlmostEqual(recovered, spread_bps, places=5)
            self.assertAlmostEqual(out.dirty_price, out.clean_price + out.accrued_interest, places=9)

    def test_price_monotonicity_and_bounds(self) -> None:
        spreads = [20.0, 100.0, 250.0, 600.0, 1200.0]
        prices = [price_from_spread(self.sample_bond, self.val_date, self.curve, s) for s in spreads]
        for i in range(len(prices) - 1):
            self.assertGreater(prices[i].clean_price, prices[i + 1].clean_price)
            self.assertGreater(prices[i].dv01, 0.0)
            self.assertLessEqual(prices[i].dirty_price, prices[i].total_undiscounted_cf + 1e-6)

    def test_zero_coupon_bond_pricing(self) -> None:
        zcb = BondSpec(
            bond_id="ZCB-001",
            face_value=100.0,
            coupon_rate=0.0,
            coupon_freq=0,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            day_count="ACT/365",
            rating="A",
            sector="Tech",
            seniority="Senior_Secured",
            liquidity_tier="Semi_Liquid",
        )
        out = price_from_spread(zcb, self.val_date, self.curve, 120.0)
        self.assertEqual(out.accrued_interest, 0.0)
        self.assertEqual(out.clean_price, out.dirty_price)
        self.assertLess(out.clean_price, 100.0)
        self.assertGreater(out.clean_price, 0.0)

    def test_invalid_bond_rejected(self) -> None:
        matured = BondSpec(
            bond_id="BAD-001",
            face_value=100.0,
            coupon_rate=0.07,
            coupon_freq=2,
            issue_date=date(2020, 1, 1),
            maturity_date=date(2026, 6, 1),
            day_count="30/360",
            rating="AA",
            sector="Utilities",
            seniority="Senior_Unsecured",
            liquidity_tier="Liquid",
        )
        with self.assertRaises(ValueError):
            price_from_spread(matured, self.val_date, self.curve, 50.0)


if __name__ == "__main__":
    unittest.main()
