"""Invariant, calibration, and epistemic monotonicity tests for MondrianConformalValuator."""

import unittest
from datetime import date

from src.valuation_engine.calibrator import MondrianConformalValuator
from src.valuation_engine.market_data import generate_synthetic_market
from src.valuation_engine.metrics import audit_prediction_invariants, evaluate_predictions


class TestConformalCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.val_date = date(2026, 6, 15)
        cls.df, cls.curve = generate_synthetic_market(n_bonds=1200, seed=7, valuation_date=cls.val_date)
        cls.train_df = cls.df.iloc[:720].reset_index(drop=True)
        cls.calib_df = cls.df.iloc[720:960].reset_index(drop=True)
        cls.test_df = cls.df.iloc[960:].reset_index(drop=True)

        cls.valuator = MondrianConformalValuator(random_state=7, n_peers=8)
        cls.valuator.fit(cls.train_df, cls.calib_df, cls.val_date, cls.curve)
        cls.preds_df = cls.valuator.predict_dataframe(cls.test_df, cls.val_date, cls.curve)
        cls.summary = evaluate_predictions(cls.test_df, cls.preds_df)

    def test_strict_prediction_invariants(self) -> None:
        audit = audit_prediction_invariants(self.preds_df)
        self.assertTrue(audit["all_passed"], f"Invariant audit failed: {audit}")

    def test_finite_sample_conformal_coverage(self) -> None:
        # Finite-sample conformal guarantee with small sample fluctuation tolerance on n=240 test set
        self.assertGreaterEqual(self.summary["coverage_95"], 0.89)
        self.assertGreaterEqual(self.summary["coverage_80"], 0.72)
        self.assertGreaterEqual(self.summary["price_coverage_95"], 0.89)
        for tier, stats in self.summary["by_liquidity_tier"].items():
            self.assertGreaterEqual(
                stats["coverage_95"],
                0.85,
                f"Under-coverage in tier {tier}: {stats['coverage_95']}",
            )

    def test_staleness_increases_epistemic_uncertainty(self) -> None:
        base_row = self.test_df[self.test_df["liquidity_tier"] == "Illiquid"].iloc[[0]].copy()
        fresh = base_row.copy()
        fresh["days_since_last_trade"] = 1.0
        stale = base_row.copy()
        stale["days_since_last_trade"] = 240.0

        res_fresh = self.valuator.predict(fresh, self.val_date, self.curve)[0]
        res_stale = self.valuator.predict(stale, self.val_date, self.curve)[0]
        self.assertGreater(res_stale.epistemic_score, res_fresh.epistemic_score)
        width_fresh = res_fresh.spread_high_95_bps - res_fresh.spread_low_95_bps
        width_stale = res_stale.spread_high_95_bps - res_stale.spread_low_95_bps
        self.assertGreater(width_stale, width_fresh)

    def test_deterministic_reproducibility(self) -> None:
        v2 = MondrianConformalValuator(random_state=7, n_peers=8)
        v2.fit(self.train_df, self.calib_df, self.val_date, self.curve)
        p2 = v2.predict_dataframe(self.test_df.head(25), self.val_date, self.curve)
        self.assertTrue(self.preds_df.head(25).equals(p2))


if __name__ == "__main__":
    unittest.main()
