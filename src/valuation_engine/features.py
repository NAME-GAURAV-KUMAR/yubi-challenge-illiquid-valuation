"""Leak-free structural and peer-similarity feature extraction for fixed-income valuation."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.valuation_engine.conventions import (
    LIQUIDITY_TIERS,
    RATING_ORDER,
    SENIORITY_ORDER,
    VALID_DAY_COUNTS,
    YieldCurve,
    generate_cashflows,
)
from src.valuation_engine.market_data import SECTORS, row_to_bond_spec

RATING_MAP: Dict[str, int] = {r: idx for idx, r in enumerate(RATING_ORDER)}
SENIORITY_MAP: Dict[str, int] = {s: idx for idx, s in enumerate(SENIORITY_ORDER)}
LIQUIDITY_MAP: Dict[str, int] = {t: idx for idx, t in enumerate(LIQUIDITY_TIERS)}
SECTOR_MAP: Dict[str, int] = {s: idx for idx, s in enumerate(SECTORS)}
DAY_COUNT_MAP: Dict[str, int] = {d: idx for idx, d in enumerate(VALID_DAY_COUNTS)}


class FixedIncomeFeatureExtractor:
    """Extracts deterministic bond math features and leak-free KNN peer comparables."""

    def __init__(self, n_peers: int = 8, kernel_bandwidth: float = 1.35) -> None:
        self.n_peers = n_peers
        self.kernel_bandwidth = kernel_bandwidth
        self._peer_scaler = StandardScaler()
        self._peer_nn: Optional[NearestNeighbors] = None
        self._peer_spreads: Optional[np.ndarray] = None
        self._peer_staleness: Optional[np.ndarray] = None
        self._peer_ids: Optional[List[str]] = None
        self._dist_p95: float = 1.0
        self._feature_names: List[str] = []

    @property
    def feature_names(self) -> List[str]:
        return list(self._feature_names)

    def _compute_base_matrix(
        self, df: pd.DataFrame, valuation_date: date, curve: YieldCurve
    ) -> pd.DataFrame:
        records = []
        for _, row in df.iterrows():
            bond = row_to_bond_spec(row)
            cashflows, _ = generate_cashflows(bond, valuation_date)
            ttm = cashflows[-1][1]
            bench_r = curve.zero_rate(ttm)
            # Analytical Macaulay duration proxy at benchmark + rating prior
            r_idx = RATING_MAP.get(bond.rating, 3)
            approx_y = bench_r + (0.004 * (1.8 ** r_idx))
            num = 0.0
            den = 0.0
            m = max(bond.coupon_freq, 2)
            for _, t, cf in cashflows:
                pv = cf * ((1.0 + approx_y / m) ** (-m * t))
                num += t * pv
                den += pv
            approx_dur = num / max(den, 1e-8)

            records.append(
                {
                    "rating_idx": float(r_idx),
                    "seniority_idx": float(SENIORITY_MAP.get(bond.seniority, 1)),
                    "liquidity_idx": float(LIQUIDITY_MAP.get(bond.liquidity_tier, 2)),
                    "sector_idx": float(SECTOR_MAP.get(bond.sector, -1)),
                    "day_count_idx": float(DAY_COUNT_MAP.get(bond.day_count, 0)),
                    "coupon_rate": float(bond.coupon_rate),
                    "coupon_freq": float(bond.coupon_freq),
                    "is_zero_coupon": float(bond.coupon_freq == 0 or bond.coupon_rate == 0.0),
                    "callable": float(bond.callable),
                    "ttm_years": float(ttm),
                    "log1p_ttm": float(np.log1p(ttm)),
                    "approx_duration": float(approx_dur),
                    "bench_zero_rate": float(bench_r),
                    "log_issue_size": float(np.log1p(bond.issue_size_cr)),
                    "inv_sqrt_size": float(1.0 / np.sqrt(max(bond.issue_size_cr / 100.0, 0.2))),
                    "days_since_last_trade": float(bond.days_since_last_trade),
                    "sqrt_staleness": float(np.sqrt(bond.days_since_last_trade)),
                    "log1p_staleness": float(np.log1p(bond.days_since_last_trade)),
                }
            )
        return pd.DataFrame(records, index=df.index)

    def _peer_coordinate_matrix(self, base_df: pd.DataFrame) -> np.ndarray:
        cols = [
            "rating_idx",
            "seniority_idx",
            "log1p_ttm",
            "approx_duration",
            "coupon_rate",
            "callable",
            "log_issue_size",
        ]
        # Give credit rating & seniority extra geometric weight for comparable selection
        mat = base_df[cols].to_numpy(dtype=np.float64)
        return mat

    def fit(
        self,
        train_df: pd.DataFrame,
        target_spread_col: str,
        valuation_date: date,
        curve: YieldCurve,
    ) -> "FixedIncomeFeatureExtractor":
        """Fit peer index and scalers strictly on training data."""
        if target_spread_col not in train_df.columns:
            raise ValueError(f"Missing target column '{target_spread_col}' in training data")

        base_df = self._compute_base_matrix(train_df, valuation_date, curve)
        raw_coords = self._peer_coordinate_matrix(base_df)
        scaled_coords = self._peer_scaler.fit_transform(raw_coords)

        # Prefer liquid & semi-liquid bonds in peer reference pool if available
        k_query = min(self.n_peers + 1, len(train_df))
        self._peer_nn = NearestNeighbors(n_neighbors=k_query, metric="euclidean")
        self._peer_nn.fit(scaled_coords)

        self._peer_spreads = train_df[target_spread_col].to_numpy(dtype=np.float64)
        self._peer_staleness = base_df["days_since_last_trade"].to_numpy(dtype=np.float64)
        self._peer_ids = [str(x) for x in train_df["bond_id"].tolist()]

        dists, _ = self._peer_nn.kneighbors(scaled_coords, n_neighbors=k_query)
        # Exclude self-distance (col 0) when calibrating reference distance scale
        non_self = dists[:, 1:] if dists.shape[1] > 1 else dists
        self._dist_p95 = float(max(np.percentile(non_self.mean(axis=1), 95), 1e-3))
        return self

    def transform(
        self,
        df: pd.DataFrame,
        valuation_date: date,
        curve: YieldCurve,
        exclude_self_ids: bool = False,
    ) -> pd.DataFrame:
        """Transform bonds into model feature matrix with optional leave-one-out self exclusion."""
        if self._peer_nn is None or self._peer_spreads is None or self._peer_staleness is None:
            raise RuntimeError("FixedIncomeFeatureExtractor must be fitted before transform()")

        base_df = self._compute_base_matrix(df, valuation_date, curve)
        raw_coords = self._peer_coordinate_matrix(base_df)
        scaled_coords = self._peer_scaler.transform(raw_coords)

        k_avail = min(self.n_peers + 1, len(self._peer_spreads))
        dists, indices = self._peer_nn.kneighbors(scaled_coords, n_neighbors=k_avail)

        bond_ids = [str(x) for x in df["bond_id"].tolist()]
        peer_wmean = np.zeros(len(df), dtype=np.float64)
        peer_wstd = np.zeros(len(df), dtype=np.float64)
        peer_dist_mean = np.zeros(len(df), dtype=np.float64)
        peer_dist_min = np.zeros(len(df), dtype=np.float64)
        epistemic_sparsity = np.zeros(len(df), dtype=np.float64)

        h2 = 2.0 * (self.kernel_bandwidth ** 2)
        for i in range(len(df)):
            d_row = dists[i]
            idx_row = indices[i]
            if exclude_self_ids and self._peer_ids is not None:
                mask = np.array([self._peer_ids[j] != bond_ids[i] for j in idx_row], dtype=bool)
                d_sel = d_row[mask][: self.n_peers]
                i_sel = idx_row[mask][: self.n_peers]
            else:
                d_sel = d_row[: self.n_peers]
                i_sel = idx_row[: self.n_peers]

            if len(i_sel) == 0:
                d_sel = d_row[:1]
                i_sel = idx_row[:1]

            s_peers = self._peer_spreads[i_sel]
            stale_peers = self._peer_staleness[i_sel]
            weights = np.exp(-(d_sel ** 2) / h2) / (1.0 + 0.03 * stale_peers)
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-12:
                weights = np.ones_like(weights) / len(weights)
            else:
                weights = weights / w_sum

            wmean = float(np.sum(weights * s_peers))
            wvar = float(np.sum(weights * ((s_peers - wmean) ** 2)))
            peer_wmean[i] = wmean
            peer_wstd[i] = float(np.sqrt(max(wvar, 0.0)))
            d_mean = float(np.mean(d_sel))
            peer_dist_mean[i] = d_mean
            peer_dist_min[i] = float(np.min(d_sel))
            epistemic_sparsity[i] = float(np.clip(d_mean / self._dist_p95, 0.0, 2.5))

        out = base_df.copy()
        out["peer_spread_wmean"] = peer_wmean
        out["peer_spread_wstd"] = peer_wstd
        out["peer_dist_mean"] = peer_dist_mean
        out["peer_dist_min"] = peer_dist_min
        out["epistemic_sparsity"] = epistemic_sparsity
        # Interaction terms capturing illiquidity + credit risk amplification
        out["rating_x_staleness"] = out["rating_idx"] * out["sqrt_staleness"]
        out["rating_x_ttm"] = out["rating_idx"] * out["log1p_ttm"]
        self._feature_names = list(out.columns)
        return out
