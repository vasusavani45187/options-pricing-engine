"""
run_analysis.py
===============
Reproducible offline execution script for Project 2: Quantitative Options Pricing Engine.

Runs:
  1. Complete pytest unit-test suite
  2. Pricing & validation across synthetic sample contracts (data/sample_options.csv)
  3. Analytical vs finite-difference Greeks validation
  4. CRR Binomial convergence analysis vs Black-Scholes
  5. Monte Carlo (Standard vs Antithetic) convergence analysis
  6. European vs American comparison across Spot & Dividend regimes
  7. All 8 Matplotlib charts in results/charts/
  8. All CSV tables in results/metrics/
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.binomial import binomial_convergence_table, binomial_price
from src.monte_carlo import mc_convergence_table
from src.validation import evaluate_contract_suite, validate_greeks_vs_finite_difference
from src.visualization import (
    plot_binomial_convergence,
    plot_european_vs_american,
    plot_greeks_vs_spot,
    plot_monte_carlo_convergence,
    plot_price_vs_rate,
    plot_price_vs_spot,
    plot_price_vs_time,
    plot_price_vs_volatility,
)


def main() -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    charts_dir = PROJECT_ROOT / "results" / "charts"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run unit tests
    print("=== Running pytest suite ===")
    test_proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(PROJECT_ROOT / "tests"), "-v", "--tb=short"],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if test_proc.returncode != 0:
        raise RuntimeError("Unit tests failed; aborting analysis.")

    # 2. Evaluate synthetic sample contracts
    print("\n=== Evaluating synthetic sample contracts ===")
    sample_df = pd.read_csv(PROJECT_ROOT / "data" / "sample_options.csv")
    suite_df = evaluate_contract_suite(sample_df, binomial_steps=400, mc_paths=100_000, seed=42)
    suite_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    print(suite_df[["contract_id", "option_type", "bs_price", "crr_european", "crr_american", "mc_anti_price", "mc_anti_se", "parity_residual", "iv_recovery_error"]].to_string(index=False))

    # 3. Finite-difference Greeks validation (ATM call & put)
    greeks_call = validate_greeks_vs_finite_difference(100.0, 100.0, 1.0, 0.05, 0.20, "call", q=0.02)
    greeks_call["option_type"] = "call"
    greeks_put = validate_greeks_vs_finite_difference(100.0, 100.0, 1.0, 0.05, 0.20, "put", q=0.02)
    greeks_put["option_type"] = "put"
    greeks_df = pd.concat([greeks_call, greeks_put], ignore_index=True)
    greeks_df.to_csv(metrics_dir / "greeks_validation.csv", index=False)

    # 4. Binomial convergence
    binom_steps = [10, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000]
    binom_df = binomial_convergence_table(100.0, 100.0, 1.0, 0.05, 0.20, binom_steps, "call", q=0.0)
    binom_df.to_csv(metrics_dir / "binomial_convergence.csv", index=False)

    # 5. Monte Carlo convergence
    mc_paths = [500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000]
    mc_df = mc_convergence_table(100.0, 100.0, 1.0, 0.05, 0.20, mc_paths, "call", seed=42, q=0.0)
    mc_df.to_csv(metrics_dir / "monte_carlo_convergence.csv", index=False)

    # 6. European vs American table
    spots = np.linspace(70.0, 130.0, 13)
    ea_rows = []
    for s in spots:
        eu_p = binomial_price(float(s), 100.0, 1.0, 0.05, 0.25, 250, "put", "european", 0.0)
        am_p = binomial_price(float(s), 100.0, 1.0, 0.05, 0.25, 250, "put", "american", 0.0)
        eu_c = binomial_price(float(s), 100.0, 1.0, 0.05, 0.25, 250, "call", "european", 0.04)
        am_c = binomial_price(float(s), 100.0, 1.0, 0.05, 0.25, 250, "call", "american", 0.04)
        ea_rows.append({
            "S": float(s),
            "eu_put_q0": eu_p,
            "am_put_q0": am_p,
            "put_early_exercise_prem": am_p - eu_p,
            "eu_call_q4pct": eu_c,
            "am_call_q4pct": am_c,
            "call_early_exercise_prem": am_c - eu_c,
        })
    pd.DataFrame(ea_rows).to_csv(metrics_dir / "european_vs_american.csv", index=False)

    # 7. Generate all 8 charts
    print("\n=== Generating charts ===")
    plot_price_vs_spot(output_path=charts_dir / "01_price_vs_spot.png")
    plot_price_vs_volatility(output_path=charts_dir / "02_price_vs_volatility.png")
    plot_price_vs_time(output_path=charts_dir / "03_price_vs_time.png")
    plot_price_vs_rate(output_path=charts_dir / "04_price_vs_rate.png")
    plot_greeks_vs_spot(output_path=charts_dir / "05_greeks_vs_spot.png")
    plot_binomial_convergence(binom_df, output_path=charts_dir / "06_binomial_convergence.png")
    plot_monte_carlo_convergence(mc_df, output_path=charts_dir / "07_monte_carlo_convergence.png")
    plot_european_vs_american(output_path=charts_dir / "08_european_vs_american.png")
    print("Analysis complete. Outputs saved to results/metrics/ and results/charts/.")


if __name__ == "__main__":
    main()
