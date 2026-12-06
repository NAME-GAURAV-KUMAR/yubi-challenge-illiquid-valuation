"""End-to-end training, Mondrian conformal calibration, stress testing, and HTML reporting."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.valuation_engine.calibrator import MondrianConformalValuator
from src.valuation_engine.market_data import generate_synthetic_market
from src.valuation_engine.metrics import evaluate_predictions


def _build_html_report(
    metrics: Dict[str, Any],
    stress_metrics: Dict[str, Any],
    latency: Dict[str, float],
    sample_rows: pd.DataFrame,
) -> str:
    """Render a self-contained HTML calibration & valuation dashboard."""
    tier_rows = ""
    bar_svg_items = []
    tiers = list(metrics["by_liquidity_tier"].keys())
    for idx, tier in enumerate(tiers):
        t = metrics["by_liquidity_tier"][tier]
        cov95_pct = t["coverage_95"] * 100.0
        cov80_pct = t["coverage_80"] * 100.0
        tier_rows += (
            f"<tr><td><strong>{tier}</strong></td>"
            f"<td>{t['count']}</td>"
            f"<td>{t['spread_mae_bps']} bps</td>"
            f"<td>{t['price_mae_pts']}</td>"
            f"<td>{cov80_pct:.1f}%</td>"
            f"<td>{cov95_pct:.1f}%</td>"
            f"<td>{t['mpiw_95_bps']} bps</td>"
            f"<td>{t['winkler_95_bps']}</td>"
            f"<td>{t['mean_epistemic_score']:.2f}</td></tr>"
        )
        x_base = 55 + idx * 145
        h95 = min(cov95_pct * 1.4, 150.0)
        h80 = min(cov80_pct * 1.4, 150.0)
        bar_svg_items.append(
            f'<rect x="{x_base}" y="{170 - h80:.1f}" width="38" height="{h80:.1f}" fill="#38bdf8" rx="4"/>'
            f'<rect x="{x_base + 44}" y="{170 - h95:.1f}" width="38" height="{h95:.1f}" fill="#22c55e" rx="4"/>'
            f'<text x="{x_base + 41}" y="190" fill="#cbd5e1" font-size="11" text-anchor="middle">{tier}</text>'
            f'<text x="{x_base + 19}" y="{164 - h80:.1f}" fill="#e2e8f0" font-size="10" text-anchor="middle">{cov80_pct:.0f}%</text>'
            f'<text x="{x_base + 63}" y="{164 - h95:.1f}" fill="#e2e8f0" font-size="10" text-anchor="middle">{cov95_pct:.0f}%</text>'
        )

    sample_html = ""
    for _, r in sample_rows.iterrows():
        sample_html += (
            f"<tr><td>{r['bond_id']}</td><td>{r['rating']}</td><td>{r['liquidity_tier']}</td>"
            f"<td>{r['days_since_last_trade']:.1f}d</td>"
            f"<td>{r['spread_point_bps']:.1f} bps</td>"
            f"<td>[{r['spread_low_95_bps']:.1f}, {r['spread_high_95_bps']:.1f}]</td>"
            f"<td>{r['clean_price_point']:.3f}</td>"
            f"<td>[{r['clean_price_low_95']:.3f}, {r['clean_price_high_95']:.3f}]</td>"
            f"<td>{r['confidence_grade']}</td></tr>"
        )

    svg_chart = (
        '<svg viewBox="0 0 500 210" width="100%" height="210" xmlns="http://www.w3.org/2000/svg">'
        '<line x1="35" y1="170" x2="475" y2="170" stroke="#475569" stroke-width="1"/>'
        f'<line x1="35" y1="{170 - 95 * 1.4:.1f}" x2="475" y2="{170 - 95 * 1.4:.1f}" stroke="#22c55e" stroke-dasharray="4,4" stroke-width="1"/>'
        f'<line x1="35" y1="{170 - 80 * 1.4:.1f}" x2="475" y2="{170 - 80 * 1.4:.1f}" stroke="#38bdf8" stroke-dasharray="4,4" stroke-width="1"/>'
        '<text x="8" y="40" fill="#22c55e" font-size="10">95%</text>'
        '<text x="8" y="61" fill="#38bdf8" font-size="10">80%</text>'
        + "".join(bar_svg_items)
        + "</svg>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Yubi Illiquid Valuation & Conformal Calibration Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .label {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
  .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; margin-bottom: 20px; }}
  th, td {{ padding: 9px 11px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; }}
  th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
  h1, h2 {{ color: #f8fafc; }}
</style>
</head>
<body>
  <h1>Illiquid Asset Valuation & Uncertainty Calibration</h1>
  <div class="grid">
    <div class="card"><div class="label">Test Clean Price MAE</div><div class="val">{metrics['price_mae_pts']} pts</div></div>
    <div class="card"><div class="label">Oracle Fair Price MAE</div><div class="val">{metrics.get('oracle_fair_price_mae_pts', 'N/A')} pts</div></div>
    <div class="card"><div class="label">95% Empirical Coverage</div><div class="val">{metrics['coverage_95']*100:.2f}%</div></div>
    <div class="card"><div class="label">80% Empirical Coverage</div><div class="val">{metrics['coverage_80']*100:.2f}%</div></div>
    <div class="card"><div class="label">Batch Latency (p95 / bond)</div><div class="val">{latency['per_bond_p95_ms']:.3f} ms</div></div>
    <div class="card"><div class="label">Invariants Passed</div><div class="val">{metrics['invariants']['all_passed']}</div></div>
  </div>
  <div class="card" style="margin-bottom:20px;">
    <h2>Mondrian Conformal Coverage vs. Target (80% / 95%)</h2>
    {svg_chart}
  </div>
  <h2>Stratified Performance by Liquidity Tier</h2>
  <table>
    <thead><tr><th>Tier</th><th>N</th><th>Spread MAE</th><th>Price MAE</th><th>Cov 80%</th><th>Cov 95%</th><th>MPIW 95%</th><th>Winkler 95%</th><th>Epistemic</th></tr></thead>
    <tbody>{tier_rows}</tbody>
  </table>
  <h2>Adversarial Stress Regime (+180 bps Shock, 1.4x Volatility)</h2>
  <p>Out-of-distribution stress Clean Price MAE: <strong>{stress_metrics['price_mae_pts']} pts</strong> | Spread MAE: <strong>{stress_metrics['spread_mae_bps']} bps</strong> | 95% Coverage: <strong>{stress_metrics['coverage_95']*100:.2f}%</strong> | Invariants Valid: <strong>{stress_metrics['invariants']['all_passed']}</strong></p>
  <h2>Sample Illiquid Bond Valuation Sheet</h2>
  <table>
    <thead><tr><th>Bond ID</th><th>Rating</th><th>Tier</th><th>Staleness</th><th>Point Spread</th><th>95% Spread CI</th><th>Clean Price</th><th>95% Price CI</th><th>Confidence</th></tr></thead>
    <tbody>{sample_html}</tbody>
  </table>
</body>
</html>
"""


def run_end_to_end(
    n_bonds: int = 1500,
    seed: int = 42,
    output_dir: str | Path = "outputs",
    benchmark_iters: int = 5,
) -> Dict[str, Any]:
    """Run full train/calib/test split, stress test, latency benchmark, and export artifacts."""
    t0 = time.perf_counter()
    valuation_date = date(2026, 6, 15)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df, curve = generate_synthetic_market(n_bonds=n_bonds, seed=seed, valuation_date=valuation_date)

    # Strict temporal split: 60% train, 20% calibration, 20% out-of-sample test
    n_train = int(0.60 * len(df))
    n_calib = int(0.20 * len(df))
    train_df = df.iloc[:n_train].reset_index(drop=True)
    calib_df = df.iloc[n_train : n_train + n_calib].reset_index(drop=True)
    test_df = df.iloc[n_train + n_calib :].reset_index(drop=True)

    t_fit_start = time.perf_counter()
    valuator = MondrianConformalValuator(random_state=seed, n_peers=8)
    valuator.fit(train_df, calib_df, valuation_date, curve)
    fit_seconds = time.perf_counter() - t_fit_start

    # Latency benchmark on out-of-sample batch
    batch_ms = []
    preds_df = pd.DataFrame()
    for _ in range(max(benchmark_iters, 1)):
        tb0 = time.perf_counter()
        preds_df = valuator.predict_dataframe(test_df, valuation_date, curve)
        batch_ms.append((time.perf_counter() - tb0) * 1000.0)

    per_bond_ms = [ms / max(len(test_df), 1) for ms in batch_ms]
    latency = {
        "fit_seconds": round(fit_seconds, 3),
        "batch_p50_ms": round(float(np.percentile(batch_ms, 50)), 2),
        "batch_p95_ms": round(float(np.percentile(batch_ms, 95)), 2),
        "per_bond_p50_ms": round(float(np.percentile(per_bond_ms, 50)), 4),
        "per_bond_p95_ms": round(float(np.percentile(per_bond_ms, 95)), 4),
        "throughput_bonds_per_sec": round(len(test_df) / (float(np.percentile(batch_ms, 50)) / 1000.0), 1),
    }

    metrics = evaluate_predictions(test_df, preds_df)

    # Adversarial out-of-sample stress regime (spread widening + volatility spike)
    stress_df, stress_curve = generate_synthetic_market(
        n_bonds=300,
        seed=seed + 999,
        valuation_date=valuation_date,
        stress_spread_shock_bps=180.0,
        stress_volatility_mult=1.4,
    )
    stress_preds = valuator.predict_dataframe(stress_df, valuation_date, stress_curve)
    stress_metrics = evaluate_predictions(stress_df, stress_preds)

    merged_test = pd.concat(
        [
            test_df[
                [
                    "bond_id",
                    "rating",
                    "sector",
                    "seniority",
                    "days_since_last_trade",
                    "observed_spread_bps",
                    "observed_clean_price",
                ]
            ].reset_index(drop=True),
            preds_df.drop(columns=["bond_id"]).reset_index(drop=True),
        ],
        axis=1,
    )
    merged_test.to_csv(out_path / "test_valuations.csv", index=False)

    illiquid_sample = (
        merged_test[merged_test["liquidity_tier"] == "Illiquid"]
        .head(12)
        .reset_index(drop=True)
    )
    html = _build_html_report(metrics, stress_metrics, latency, illiquid_sample)
    (out_path / "calibration_report.html").write_text(html, encoding="utf-8")

    summary = {
        "total_runtime_seconds": round(time.perf_counter() - t0, 3),
        "dataset": {"n_total": n_bonds, "n_train": len(train_df), "n_calib": len(calib_df), "n_test": len(test_df)},
        "latency": latency,
        "test_metrics": metrics,
        "stress_metrics": stress_metrics,
    }
    (out_path / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
