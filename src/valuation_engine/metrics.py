"""Statistical calibration metrics, Winkler scores, and invariant verification."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.valuation_engine.conventions import LIQUIDITY_TIERS


def winkler_score(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> float:
    """Compute mean Winkler interval score (lower is better; penalizes misses by 2/alpha)."""
    width = upper - lower
    below = np.maximum(lower - y_true, 0.0)
    above = np.maximum(y_true - upper, 0.0)
    penalty = (2.0 / alpha) * (below + above)
    return float(np.mean(width + penalty))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    """Compute quantile pinball loss at level tau."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def audit_prediction_invariants(preds_df: pd.DataFrame) -> Dict[str, Any]:
    """Verify non-negotiable mathematical and financial invariants on all predictions."""
    numeric_cols = [
        "spread_point_bps",
        "spread_low_80_bps",
        "spread_high_80_bps",
        "spread_low_95_bps",
        "spread_high_95_bps",
        "clean_price_point",
        "clean_price_low_80",
        "clean_price_high_80",
        "clean_price_low_95",
        "clean_price_high_95",
        "dirty_price_point",
        "dv01",
    ]
    finite_ok = bool(np.all(np.isfinite(preds_df[numeric_cols].to_numpy(dtype=np.float64))))
    spread_nest_ok = bool(
        np.all(
            (preds_df["spread_low_95_bps"] <= preds_df["spread_low_80_bps"] + 1e-6)
            & (preds_df["spread_low_80_bps"] <= preds_df["spread_point_bps"] + 1e-6)
            & (preds_df["spread_point_bps"] <= preds_df["spread_high_80_bps"] + 1e-6)
            & (preds_df["spread_high_80_bps"] <= preds_df["spread_high_95_bps"] + 1e-6)
        )
    )
    price_nest_ok = bool(
        np.all(
            (preds_df["clean_price_low_95"] <= preds_df["clean_price_low_80"] + 1e-6)
            & (preds_df["clean_price_low_80"] <= preds_df["clean_price_point"] + 1e-6)
            & (preds_df["clean_price_point"] <= preds_df["clean_price_high_80"] + 1e-6)
            & (preds_df["clean_price_high_80"] <= preds_df["clean_price_high_95"] + 1e-6)
        )
    )
    pos_price_ok = bool(np.all(preds_df["clean_price_low_95"] > 0.0))
    dv01_ok = bool(np.all(preds_df["dv01"] > 0.0))

    return {
        "all_finite": finite_ok,
        "spread_nesting_valid": spread_nest_ok,
        "price_nesting_valid": price_nest_ok,
        "positive_prices": pos_price_ok,
        "positive_dv01": dv01_ok,
        "all_passed": finite_ok and spread_nest_ok and price_nest_ok and pos_price_ok and dv01_ok,
    }


def evaluate_predictions(test_df: pd.DataFrame, preds_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute overall and Mondrian tier-stratified accuracy and calibration metrics."""
    y_spread = test_df["observed_spread_bps"].to_numpy(dtype=np.float64)
    y_price = test_df["observed_clean_price"].to_numpy(dtype=np.float64)

    s_pt = preds_df["spread_point_bps"].to_numpy(dtype=np.float64)
    s_l80 = preds_df["spread_low_80_bps"].to_numpy(dtype=np.float64)
    s_h80 = preds_df["spread_high_80_bps"].to_numpy(dtype=np.float64)
    s_l95 = preds_df["spread_low_95_bps"].to_numpy(dtype=np.float64)
    s_h95 = preds_df["spread_high_95_bps"].to_numpy(dtype=np.float64)

    p_pt = preds_df["clean_price_point"].to_numpy(dtype=np.float64)
    p_l80 = preds_df["clean_price_low_80"].to_numpy(dtype=np.float64)
    p_h80 = preds_df["clean_price_high_80"].to_numpy(dtype=np.float64)
    p_l95 = preds_df["clean_price_low_95"].to_numpy(dtype=np.float64)
    p_h95 = preds_df["clean_price_high_95"].to_numpy(dtype=np.float64)

    cov_80 = float(np.mean((y_spread >= s_l80) & (y_spread <= s_h80)))
    cov_95 = float(np.mean((y_spread >= s_l95) & (y_spread <= s_h95)))
    price_cov_80 = float(np.mean((y_price >= p_l80) & (y_price <= p_h80)))
    price_cov_95 = float(np.mean((y_price >= p_l95) & (y_price <= p_h95)))

    summary: Dict[str, Any] = {
        "n_test": int(len(test_df)),
        "spread_mae_bps": round(float(np.mean(np.abs(y_spread - s_pt))), 3),
        "spread_rmse_bps": round(float(np.sqrt(np.mean((y_spread - s_pt) ** 2))), 3),
        "price_mae_pts": round(float(np.mean(np.abs(y_price - p_pt))), 4),
        "price_rmse_pts": round(float(np.sqrt(np.mean((y_price - p_pt) ** 2))), 4),
        "coverage_80": round(cov_80, 4),
        "coverage_95": round(cov_95, 4),
        "price_coverage_80": round(price_cov_80, 4),
        "price_coverage_95": round(price_cov_95, 4),
        "mpiw_80_bps": round(float(np.mean(s_h80 - s_l80)), 2),
        "mpiw_95_bps": round(float(np.mean(s_h95 - s_l95)), 2),
        "mpiw_95_price_pts": round(float(np.mean(p_h95 - p_l95)), 4),
        "winkler_80_bps": round(winkler_score(y_spread, s_l80, s_h80, 0.20), 2),
        "winkler_95_bps": round(winkler_score(y_spread, s_l95, s_h95, 0.05), 2),
        "pinball_50_bps": round(pinball_loss(y_spread, s_pt, 0.50), 3),
        "invariants": audit_prediction_invariants(preds_df),
        "by_liquidity_tier": {},
    }

    if "latent_fair_clean_price" in test_df.columns:
        oracle_p = test_df["latent_fair_clean_price"].to_numpy(dtype=np.float64)
        summary["oracle_fair_price_mae_pts"] = round(float(np.mean(np.abs(oracle_p - p_pt))), 4)

    tiers = test_df["liquidity_tier"].astype(str).to_numpy()
    for tier in LIQUIDITY_TIERS:
        mask = tiers == tier
        if not np.any(mask):
            continue
        summary["by_liquidity_tier"][tier] = {
            "count": int(np.sum(mask)),
            "spread_mae_bps": round(float(np.mean(np.abs(y_spread[mask] - s_pt[mask]))), 3),
            "price_mae_pts": round(float(np.mean(np.abs(y_price[mask] - p_pt[mask]))), 4),
            "coverage_80": round(float(np.mean((y_spread[mask] >= s_l80[mask]) & (y_spread[mask] <= s_h80[mask]))), 4),
            "coverage_95": round(float(np.mean((y_spread[mask] >= s_l95[mask]) & (y_spread[mask] <= s_h95[mask]))), 4),
            "mpiw_95_bps": round(float(np.mean(s_h95[mask] - s_l95[mask])), 2),
            "mpiw_95_price_pts": round(float(np.mean(p_h95[mask] - p_l95[mask])), 4),
            "winkler_95_bps": round(winkler_score(y_spread[mask], s_l95[mask], s_h95[mask], 0.05), 2),
            "mean_epistemic_score": round(float(np.mean(preds_df.loc[mask, "epistemic_score"])), 4),
        }

    return summary
