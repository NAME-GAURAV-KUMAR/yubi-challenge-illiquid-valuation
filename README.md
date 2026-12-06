# Illiquid Asset Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge — Problem Statement 2**  
**Author:** Gaurav Kumar (`VIT Bhopal | 23BCE10424`)

A deterministic-math + Mondrian Conformalized Quantile Regression (CQR) inference engine that prices non-actively traded fixed-income instruments in spread space, maps point estimates and intervals monotonically into clean/dirty prices, and decomposes aleatoric vs. epistemic uncertainty.

## Quick Start (One-Command Execution)

Runs end-to-end training, Mondrian conformal calibration, out-of-sample testing, adversarial stress evaluation, latency benchmarking, and HTML report generation in under 15 seconds:

```bash
python run.py
```

Or using `Makefile` / Docker:

```bash
make run
# or
docker build -t yubi-illiquid-valuation:latest . && docker run --rm yubi-illiquid-valuation:latest
```

### Run Automated Test Suite & Extended Benchmark

```bash
python -m unittest discover -s tests -v
python run.py --benchmark
```

## Architectural Execution Flow

```text
Term-Sheet & Market Data (conventions.py / market_data.py)
   │
   ▼  Deterministic Cash Flows, Day-Count (30/360, ACT/360, ACT/365, ACT/ACT) & Benchmark Curve
Leak-Free Feature & Peer KNN Extractor (features.py)
   │  (Leave-one-out on train; kernel-weighted peer spread + epistemic sparsity + staleness)
   ▼
GBDT Point + Quantile Estimators + Mondrian CQR Calibrator (calibrator.py)
   │  (Stratified finite-sample quantiles across Liquid / Semi_Liquid / Illiquid tiers)
   ▼
Monotonic Spread-to-Price Inversion & Invariant Audit (metrics.py / pipeline.py)
   ├── outputs/evaluation_summary.json   (accuracy, PICP, MPIW, Winkler, latency, invariants)
   ├── outputs/test_valuations.csv       (per-bond point price, 80%/95% CIs, DV01, confidence grade)
   └── outputs/calibration_report.html   (self-contained visual calibration dashboard)
```

## Repository Structure

```text
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── run.py
├── src/
│   ├── __init__.py
│   └── valuation_engine/
│       ├── __init__.py
│       ├── conventions.py   # Day-count math, cash-flow schedule, Nelson-Siegel curve, Brent inversion
│       ├── market_data.py   # Multi-regime heteroscedastic bond market & stress simulator
│       ├── features.py      # Structural bond features + leak-free KNN comparable extractor
│       ├── calibrator.py    # GBDT point/quantile models + Mondrian CQR & uncertainty decomposition
│       ├── metrics.py       # PICP, MPIW, Winkler score, pinball loss, invariant auditor
│       ├── pipeline.py      # End-to-end orchestration, benchmarking, and HTML dashboard builder
│       └── cli.py           # CLI entry point
└── tests/
    ├── test_conventions.py        # Day-count parity, round-trip spread<->price, monotonicity
    ├── test_calibrator.py         # Nesting invariants, conformal coverage, staleness monotonicity
    └── test_adversarial_stress.py # Unseen sectors, extreme maturities, macro shock & E2E SLA
```
