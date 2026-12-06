"""Mondrian Conformalized Quantile Regression (CQR) engine for illiquid bond valuation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.valuation_engine.conventions import (
    LIQUIDITY_TIERS,
    YieldCurve,
    price_from_spread,
)
from src.valuation_engine.features import FixedIncomeFeatureExtractor
from src.valuation_engine.market_data import row_to_bond_spec


@dataclass(frozen=True)
class ValuationResult:
    """Calibrated point valuation, confidence bounds, and uncertainty decomposition."""

    bond_id: str
    liquidity_tier: str
    spread_point_bps: float
    spread_low_80_bps: float
    spread_high_80_bps: float
    spread_low_95_bps: float
    spread_high_95_bps: float
    clean_price_point: float
    clean_price_low_80: float
    clean_price_high_80: float
    clean_price_low_95: float
    clean_price_high_95: float
    dirty_price_point: float
    accrued_interest: float
    modified_duration: float
    dv01: float
    ytm: float
    aleatoric_width_95_bps: float
    epistemic_margin_95_bps: float
    epistemic_score: float
    confidence_grade: str


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample conformal quantile ceil((n+1)*(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(max(np.ceil((n + 1) * (1.0 - alpha)) / n, 0.0), 1.0)
    return float(np.quantile(scores, level, method="higher"))


class MondrianConformalValuator:
    """Inference & uncertainty calibration engine combining GBDT-CQR with Mondrian stratification."""

    def __init__(self, random_state: int = 42, n_peers: int = 8) -> None:
        self.random_state = random_state
        self.extractor = FixedIncomeFeatureExtractor(n_peers=n_peers)
        self._point_model = self._build_gbdt(loss="squared_error")
        self._q_models: Dict[float, HistGradientBoostingRegressor] = {
            0.025: self._build_gbdt(loss="quantile", quantile=0.025),
            0.10: self._build_gbdt(loss="quantile", quantile=0.10),
            0.50: self._build_gbdt(loss="quantile", quantile=0.50),
            0.90: self._build_gbdt(loss="quantile", quantile=0.90),
            0.975: self._build_gbdt(loss="quantile", quantile=0.975),
        }
        self._mondrian_q80: Dict[str, float] = {}
        self._mondrian_q95: Dict[str, float] = {}
        self._global_q80: float = 0.0
        self._global_q95: float = 0.0
        self._staleness_p95: float = 90.0
        self._fitted: bool = False

    def _build_gbdt(self, loss: str, quantile: float | None = None) -> HistGradientBoostingRegressor:
        kwargs = dict(
            loss=loss,
            max_iter=220,
            learning_rate=0.055,
            max_leaf_nodes=31,
            min_samples_leaf=18,
            l2_regularization=0.5,
            random_state=self.random_state,
        )
        if quantile is not None:
            kwargs["quantile"] = quantile
        return HistGradientBoostingRegressor(**kwargs)

    @staticmethod
    def _local_uncertainty_scale(
        X_feat: pd.DataFrame, q_low: np.ndarray, q_high: np.ndarray
    ) -> np.ndarray:
        """Combine predicted quantile dispersion with epistemic peer sparsity & staleness."""
        raw_iqr = np.maximum(q_high - q_low, 12.0)
        epistemic_mult = (
            1.0
            + 0.25 * np.clip(X_feat["epistemic_sparsity"].to_numpy(), 0.0, 2.0)
            + 0.015 * np.clip(X_feat["sqrt_staleness"].to_numpy(), 0.0, 25.0)
        )
        return raw_iqr * epistemic_mult

    def fit(
        self,
        train_df: pd.DataFrame,
        calib_df: pd.DataFrame,
        valuation_date: date,
        curve: YieldCurve,
        target_col: str = "observed_spread_bps",
    ) -> "MondrianConformalValuator":
        """Train quantile/point estimators on train_df and calibrate Mondrian CQR on calib_df."""
        if len(train_df) < 50 or len(calib_df) < 30:
            raise ValueError("Need at least 50 training rows and 30 calibration rows")

        self.extractor.fit(train_df, target_col, valuation_date, curve)
        X_train = self.extractor.transform(train_df, valuation_date, curve, exclude_self_ids=True)
        y_train = train_df[target_col].to_numpy(dtype=np.float64)

        self._staleness_p95 = float(
            max(np.percentile(train_df["days_since_last_trade"].to_numpy(), 95), 1.0)
        )

        self._point_model.fit(X_train, y_train)
        for model in self._q_models.values():
            model.fit(X_train, y_train)

        # Strict out-of-sample conformal calibration on disjoint calib_df
        X_cal = self.extractor.transform(calib_df, valuation_date, curve, exclude_self_ids=False)
        y_cal = calib_df[target_col].to_numpy(dtype=np.float64)
        tiers_cal = calib_df["liquidity_tier"].astype(str).to_numpy()

        q025, q10, _, q90, q975 = self._predict_raw_quantiles(X_cal)

        scale_80 = self._local_uncertainty_scale(X_cal, q10, q90)
        scale_95 = self._local_uncertainty_scale(X_cal, q025, q975)

        scores_80 = np.maximum(q10 - y_cal, y_cal - q90) / scale_80
        scores_95 = np.maximum(q025 - y_cal, y_cal - q975) / scale_95

        self._global_q80 = _finite_sample_conformal_quantile(scores_80, alpha=0.20)
        self._global_q95 = _finite_sample_conformal_quantile(scores_95, alpha=0.05)

        self._mondrian_q80 = {}
        self._mondrian_q95 = {}
        for tier in LIQUIDITY_TIERS:
            mask = tiers_cal == tier
            if int(np.sum(mask)) >= 25:
                self._mondrian_q80[tier] = _finite_sample_conformal_quantile(scores_80[mask], alpha=0.20)
                self._mondrian_q95[tier] = _finite_sample_conformal_quantile(scores_95[mask], alpha=0.05)
            else:
                self._mondrian_q80[tier] = self._global_q80
                self._mondrian_q95[tier] = self._global_q95

        self._fitted = True
        return self

    def _predict_raw_quantiles(
        self, X_feat: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        preds = {tau: model.predict(X_feat) for tau, model in self._q_models.items()}
        # Enforce quantile non-crossing on raw model outputs via sorting across tau
        stacked = np.vstack([preds[0.025], preds[0.10], preds[0.50], preds[0.90], preds[0.975]])
        stacked = np.sort(stacked, axis=0)
        return stacked[0], stacked[1], stacked[2], stacked[3], stacked[4]

    def predict(
        self,
        df: pd.DataFrame,
        valuation_date: date,
        curve: YieldCurve,
    ) -> List[ValuationResult]:
        """Infer calibrated spread & price point estimates with guaranteed nested intervals."""
        if not self._fitted:
            raise RuntimeError("MondrianConformalValuator must be fitted before predict()")

        X_feat = self.extractor.transform(df, valuation_date, curve, exclude_self_ids=False)
        mu_hat = self._point_model.predict(X_feat)
        q025, q10, q50, q90, q975 = self._predict_raw_quantiles(X_feat)

        scale_80 = self._local_uncertainty_scale(X_feat, q10, q90)
        scale_95 = self._local_uncertainty_scale(X_feat, q025, q975)

        tiers = df["liquidity_tier"].astype(str).tolist()
        sparsity = X_feat["epistemic_sparsity"].to_numpy()
        staleness = X_feat["days_since_last_trade"].to_numpy()

        results: List[ValuationResult] = []
        for i, (_, row) in enumerate(df.iterrows()):
            tier = tiers[i]
            c_80 = self._mondrian_q80.get(tier, self._global_q80)
            c_95 = self._mondrian_q95.get(tier, self._global_q95)

            margin_80 = c_80 * scale_80[i]
            margin_95 = c_95 * scale_95[i]

            raw_l95 = max(float(q025[i] - margin_95), 0.0)
            raw_l80 = max(float(q10[i] - margin_80), 0.0)
            raw_pt = max(float(0.65 * mu_hat[i] + 0.35 * q50[i]), 0.0)
            raw_h80 = max(float(q90[i] + margin_80), 0.0)
            raw_h95 = max(float(q975[i] + margin_95), 0.0)

            # Enforce strict invariant nesting: L95 <= L80 <= point <= H80 <= H95
            s_l95 = raw_l95
            s_l80 = max(raw_l80, s_l95)
            s_h95 = max(raw_h95, s_l95)
            s_h80 = min(max(raw_h80, s_l80), s_h95)
            s_pt = float(np.clip(raw_pt, s_l80, s_h80))

            bond = row_to_bond_spec(row)
            p_pt = price_from_spread(bond, valuation_date, curve, s_pt)
            # Monotonic inverse spread->price mapping: higher spread => lower clean price
            p_l95 = price_from_spread(bond, valuation_date, curve, s_h95).clean_price
            p_l80 = price_from_spread(bond, valuation_date, curve, s_h80).clean_price
            p_h80 = price_from_spread(bond, valuation_date, curve, s_l80).clean_price
            p_h95 = price_from_spread(bond, valuation_date, curve, s_l95).clean_price

            aleatoric_w95 = float(max(q975[i] - q025[i], 0.0))
            total_w95 = float(max(s_h95 - s_l95, 0.0))
            epistemic_m95 = float(max(total_w95 - aleatoric_w95, 0.0))

            ep_score = float(
                np.clip(
                    0.55 * (sparsity[i] / 1.5)
                    + 0.45 * min(staleness[i] / self._staleness_p95, 1.5),
                    0.0,
                    1.0,
                )
            )
            if ep_score < 0.25 and total_w95 < 90.0:
                grade = "High"
            elif ep_score < 0.55 and total_w95 < 180.0:
                grade = "Medium"
            elif ep_score < 0.80:
                grade = "Low"
            else:
                grade = "Review_Required"

            results.append(
                ValuationResult(
                    bond_id=bond.bond_id,
                    liquidity_tier=tier,
                    spread_point_bps=round(s_pt, 4),
                    spread_low_80_bps=round(s_l80, 4),
                    spread_high_80_bps=round(s_h80, 4),
                    spread_low_95_bps=round(s_l95, 4),
                    spread_high_95_bps=round(s_h95, 4),
                    clean_price_point=round(p_pt.clean_price, 4),
                    clean_price_low_80=round(p_l80, 4),
                    clean_price_high_80=round(p_h80, 4),
                    clean_price_low_95=round(p_l95, 4),
                    clean_price_high_95=round(p_h95, 4),
                    dirty_price_point=round(p_pt.dirty_price, 4),
                    accrued_interest=round(p_pt.accrued_interest, 4),
                    modified_duration=round(p_pt.modified_duration, 4),
                    dv01=round(p_pt.dv01, 5),
                    ytm=round(p_pt.ytm, 6),
                    aleatoric_width_95_bps=round(aleatoric_w95, 4),
                    epistemic_margin_95_bps=round(epistemic_m95, 4),
                    epistemic_score=round(ep_score, 4),
                    confidence_grade=grade,
                )
            )
        return results

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        valuation_date: date,
        curve: YieldCurve,
    ) -> pd.DataFrame:
        """Convenience wrapper returning predictions as a flat DataFrame."""
        results = self.predict(df, valuation_date, curve)
        return pd.DataFrame([r.__dict__ for r in results])
