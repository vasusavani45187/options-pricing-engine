"""Unit tests for Monte Carlo simulation, antithetic variates, and confidence intervals."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.black_scholes import bs_price
from src.monte_carlo import mc_convergence_table, mc_price


class TestMonteCarlo:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_matches_black_scholes_within_confidence_interval(self, option_type):
        S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.01
        bs = bs_price(S, K, T, r, sigma, option_type, q)
        res = mc_price(S, K, T, r, sigma, option_type, n_paths=100_000, antithetic=True, seed=42, q=q)
        assert float(res["ci_lower"]) <= bs <= float(res["ci_upper"])
        assert abs(float(res["price"]) - bs) < 0.15

    def test_reproducibility_with_fixed_seed(self):
        r1 = mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=20_000, antithetic=True, seed=123)
        r2 = mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=20_000, antithetic=True, seed=123)
        assert r1["price"] == r2["price"]
        assert r1["std_error"] == r2["std_error"]

    def test_antithetic_reduces_standard_error(self):
        r_std = mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=50_000, antithetic=False, seed=42)
        r_anti = mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=50_000, antithetic=True, seed=42)
        assert float(r_anti["std_error"]) < float(r_std["std_error"])

    def test_convergence_table_se_decreases(self):
        df = mc_convergence_table(100, 100, 1.0, 0.05, 0.2, [1000, 10_000, 100_000], "call", seed=42)
        assert df["mc_anti_se"].iloc[-1] < df["mc_anti_se"].iloc[0]

    def test_invalid_n_paths_raises(self):
        with pytest.raises(ValueError):
            mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=1)
        with pytest.raises(ValueError):
            mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=True)

    def test_odd_n_paths_rejected_when_antithetic_true(self):
        with pytest.raises(ValueError, match="even integer >= 4"):
            mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=101, antithetic=True)

        # Odd path count is valid when antithetic=False
        res = mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=101, antithetic=False, seed=42)
        assert res["n_paths"] == 101

    def test_antithetic_minimum_paths_edge_case(self):
        import math
        # n_paths=2 with antithetic=True yields 1 pair -> NaN std_error -> must be rejected
        with pytest.raises(ValueError, match="even integer >= 4"):
            mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=2, antithetic=True)

        # n_paths=4 with antithetic=True yields 2 pairs -> finite SE and CI
        res_4 = mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=4, antithetic=True, seed=42)
        assert res_4["n_paths"] == 4
        assert math.isfinite(float(res_4["std_error"]))
        assert math.isfinite(float(res_4["ci_lower"]))
        assert math.isfinite(float(res_4["ci_upper"]))

        # Non-antithetic n_paths=2 remains valid
        res_2 = mc_price(100, 100, 1.0, 0.05, 0.2, "call", n_paths=2, antithetic=False, seed=42)
        assert res_2["n_paths"] == 2
        assert math.isfinite(float(res_2["std_error"]))

    def test_convergence_table_reports_effective_paths(self):
        df = mc_convergence_table(100, 100, 1.0, 0.05, 0.2, [500, 1000], "call", seed=42)
        assert list(df["mc_std_effective_paths"]) == [500, 1000]
        assert list(df["mc_anti_effective_paths"]) == [500, 1000]
