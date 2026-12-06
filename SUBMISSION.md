**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Gaurav Kumar
**Institution & Roll Identifier:** VIT Bhopal | 23BCE10424
**GitHub Repository Link:** https://github.com/NAME-GAURAV-KUMAR/yubi-challenge-illiquid-valuation
**Target Commit Hash:** Frozen on `main` (submitted at cutoff)

## 1. Problem Definition
Non-actively traded corporate bonds lack continuous order-book prints, making raw price prediction unstable across coupons, maturities, and interest-rate regimes. The engineering challenge is to estimate fair value for illiquid fixed-income instruments while providing mathematically grounded confidence intervals that widen under sparse peer coverage or stale trades and never violate fixed-income no-arbitrage laws.

## 2. Solution Approach with Usecase
A fixed-income valuation desk ingests an illiquid bond's term sheet and last-trade staleness, then runs `python run.py` (or `MondrianConformalValuator.predict`):
1. **Curve & Cash-Flow Normalization:** Converts term-sheet conventions (`30/360`, `ACT/360`, `ACT/365`, `ACT/ACT`) into deterministic cash flows and benchmark zero rates.
2. **Comparable-Peer Retrieval:** Finds nearest liquid/semi-liquid comparables in risk-factor space without target leakage.
3. **Spread & Interval Inference:** Predicts credit-plus-liquidity spread and heteroscedastic 80%/95% conformal bounds stratified by liquidity tier.
4. **Deterministic Price Mapping & Grading:** Inverts spreads into clean/dirty prices, DV01, modified duration, epistemic score, and an actionable `Confidence_Grade` (`High` to `Review_Required`).

**Decision Trade-Off & Rationale:** We predict **Z-spread over a Nelson-Siegel curve** rather than clean price directly. Regressing clean price conflates interest-rate duration with credit risk; pricing in spread space guarantees coupon/maturity consistency and preserves exact coverage when inverted monotonically to clean price.

## 3. User Interface Design
Automated runs emit a self-contained dark-mode HTML dashboard (`outputs/calibration_report.html`) featuring KPI cards (Price MAE, Oracle MAE, 80%/95% coverage, p95 per-bond latency), an inline SVG bar chart comparing empirical vs. target Mondrian coverage across liquidity tiers, stress-regime diagnostics, and an illiquid bond valuation blotter with 95% spread/price bands.

## 4. System Architecture & Technical Approach
- **Deterministic Pricing (`conventions.py`):** Models benchmark rates via Nelson-Siegel $r(t)$ and prices cash flows $P(s) = \sum_i CF_i (1 + (r(t_i)+s)/m)^{-m t_i} - AI$, with Brent root-finding (`xtol=1e-8`) for spread-price inversion.
- **Leak-Free Peer Features (`features.py`):** Standardizes `(rating, seniority, log1p(ttm), approx_duration, coupon, callable, log_issue_size)` and uses `NearestNeighbors` ($k=8$) with Gaussian distance and staleness decay weights. Training transforms enforce leave-one-out self-exclusion.
- **Mondrian CQR (`calibrator.py`):** Trains `HistGradientBoostingRegressor` for mean and quantiles $\tau \in \{0.025, 0.10, 0.50, 0.90, 0.975\}$ on 60% train data. On 20% disjoint calibration data, computes normalized conformity scores $E_i = \max(\hat{q}_{\alpha/2}-Y_i, Y_i-\hat{q}_{1-\alpha/2}) / s(X_i)$, where $s(X_i)$ scales predicted IQR by peer sparsity and $\sqrt{\text{staleness}}$. Finite-sample conformal quantiles $Q_{1-\alpha, g}$ are computed per liquidity tier (`Liquid`, `Semi_Liquid`, `Illiquid`).

## 5. Invariants, Concurrency & Edge Conditions
- **Pricing Invariants:** Strict positive clean prices, $P(s_2) < P(s_1)$ for $s_2 > s_1$, $\text{DV01} > 0$, and zero NaN/Inf outputs.
- **Interval Nesting:** Enforces $L_{95} \le L_{80} \le \hat{y} \le H_{80} \le H_{95}$ in spread space and reverses order monotonically in clean-price space.
- **Edge & Adversarial Cases Tested:** Zero-coupon bonds, leap-year `ACT/ACT` spans, matured-bond validation errors, unseen sector strings, extreme maturities (45 days to 29 years), 720-day staleness, and +180 bps macro stress shocks (`tests/`).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on 1,500 synthetic bonds (900 train / 300 calib / 300 temporal out-of-sample test; Python 3.13, seed=42):
- **Accuracy:** Spread MAE `42.24 bps`, Clean Price MAE `1.9416 pts`, Latent Oracle Fair-Price MAE `1.1034 pts`.
- **Calibration:** 95% coverage `93.67%` (`Liquid 94.49%`, `Semi_Liquid 89.58%`, `Illiquid 97.40%`); 80% coverage `78.00%`; Winkler-95 `421.28 bps`. Epistemic score scales monotonically with illiquidity (`0.20` Liquid → `0.27` Semi-Liquid → `0.44` Illiquid).
- **Latency:** Fit `3.37 s`; inference p50 `0.903 ms/bond`, p95 `0.969 ms/bond` (`1,107.2 bonds/s`).
- **Stress (+180 bps shock, 1.4x vol):** All structural/nesting invariants pass (`all_passed=True`); static coverage drops to `39.33%` due to non-exchangeable shift.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Splitting 20% data for CQR sacrifices some GBDT sample efficiency to guarantee distribution-free finite-sample coverage without parametric Gaussian assumptions.
- **10x Bottleneck & Remediation:** At 15,000+ bonds, per-row Python loops in `generate_cashflows` and single-process `NearestNeighbors` become CPU-bound. Remediation: vectorize cash-flow discounting with NumPy tensorized grids, swap exact KNN for HNSW (`faiss`), and run Adaptive Conformal Inference (ACI) rolling quantile updates to preserve coverage under macro regime shifts.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini 4 Hydrogen (Antigravity) for architecture design, code generation, and test scaffolding.
- **Flaw Diagnosed & Fixed:** During initial construction of `generate_cashflows` in `src/valuation_engine/conventions.py`, an intermediate accrued-interest expression divided by `accrual_period` while simultaneously scaling by `1 / coupon_freq` twice, alongside leaving a redundant computation path. Reviewing the accrual logic caught the double-division risk; we replaced it with exact pro-rata `coupon_amt * (elapsed / full_span)` between adjacent coupon dates and verified exact clean/dirty/accrued parity in `test_conventions.py`.
