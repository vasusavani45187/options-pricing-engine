"""Unit tests for analytical Option Greeks vs central finite differences."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.greeks import compute_all_greeks, delta, gamma, rho, theta, vega
from src.validation import validate_greeks_vs_finite_difference


class TestGreeks:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    @pytest.mark.parametrize("q", [0.0, 0.03])
    def test_greeks_match_finite_differences(self, option_type, q):
        df = validate_greeks_vs_finite_difference(
            S=105.0, K=100.0, T=0.75, r=0.04, sigma=0.25, option_type=option_type, q=q
        )
        for _, row in df.iterrows():
            assert row["abs_diff"] < 1e-4, f"{row['greek']} diff too large: {row['abs_diff']}"

    def test_call_put_delta_gamma_vega_relationships(self):
        d_c = delta(100, 100, 1.0, 0.05, 0.2, "call", q=0.02)
        d_p = delta(100, 100, 1.0, 0.05, 0.2, "put", q=0.02)
        # Call delta - Put delta = exp(-qT)
        import math
        assert abs((d_c - d_p) - math.exp(-0.02 * 1.0)) < 1e-12
        assert gamma(100, 100, 1.0, 0.05, 0.2, q=0.02) > 0.0
        assert vega(100, 100, 1.0, 0.05, 0.2, q=0.02) > 0.0

    def test_scaled_units_conventions(self):
        g = compute_all_greeks(100.0, 100.0, 1.0, 0.05, 0.20, "call")
        assert abs(g["vega_per_pct"] - g["vega"] / 100.0) < 1e-12
        assert abs(g["rho_per_pct"] - g["rho"] / 100.0) < 1e-12
        assert abs(g["theta_per_day"] - g["theta"] / 365.0) < 1e-12

    def test_boundary_zero_time_and_zero_vol(self):
        assert delta(110, 100, 0.0, 0.05, 0.2, "call") == 1.0
        assert delta(90, 100, 0.0, 0.05, 0.2, "put") == -1.0
        assert gamma(100, 100, 0.0, 0.05, 0.2) == 0.0
        assert vega(100, 100, 1.0, 0.05, 0.0) == 0.0
        assert theta(100, 100, 0.0, 0.05, 0.2, "call") == 0.0
        assert rho(100, 100, 0.0, 0.05, 0.2, "call") == 0.0
