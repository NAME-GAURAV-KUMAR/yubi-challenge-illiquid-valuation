"""Adversarial stress tests: unseen sectors, extreme maturities, macro shocks, and E2E SLA."""

import tempfile
import unittest
from datetime import date, timedelta

from src.valuation_engine.calibrator import MondrianConformalValuator
from src.valuation_engine.market_data import generate_synthetic_market
from src.valuation_engine.metrics import audit_prediction_invariants
from src.valuation_engine.pipeline import run_end_to_end


class TestAdversarialStress(unittest.TestCase):
    def test_unseen_categories_and_extreme_maturities(self) -> None:
        val_date = date(2026, 6, 15)
        df, curve = generate_synthetic_market(n_bonds=400, seed=11, valuation_date=val_date)
        valuator = MondrianConformalValuator(random_state=11, n_peers=6)
        valuator.fit(df.iloc[:280], df.iloc[280:380], val_date, curve)

        adv = df.iloc[380:385].copy().reset_index(drop=True)
        adv.loc[0, "sector"] = "Unseen_SpaceTech"
        adv.loc[1, "maturity_date"] = (val_date + timedelta(days=45)).isoformat()
        adv.loc[2, "maturity_date"] = (val_date + timedelta(days=365 * 29)).isoformat()
        adv.loc[3, "coupon_freq"] = 0
        adv.loc[3, "coupon_rate"] = 0.0
        adv.loc[4, "issue_size_cr"] = 5.0
        adv.loc[4, "days_since_last_trade"] = 720.0

        preds = valuator.predict_dataframe(adv, val_date, curve)
        audit = audit_prediction_invariants(preds)
        self.assertTrue(audit["all_passed"], f"Adversarial invariant failed: {audit}")

    def test_end_to_end_pipeline_and_sla(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = run_end_to_end(n_bonds=600, seed=21, output_dir=tmpdir, benchmark_iters=2)
            self.assertLess(summary["total_runtime_seconds"], 180.0)
            self.assertTrue(summary["test_metrics"]["invariants"]["all_passed"])
            self.assertTrue(summary["stress_metrics"]["invariants"]["all_passed"])


if __name__ == "__main__":
    unittest.main()
