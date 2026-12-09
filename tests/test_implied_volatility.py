"""Unit tests for implied volatility Newton-Raphson + bisection solver."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.black_scholes import bs_price, no_arbitrage_bounds
from src.implied_volatility import implied_volatility, implied_volatility_details


class TestImpliedVolatility:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    @pytest.mark.parametrize("S", [80.0, 100.0, 125.0])
    @pytest.mark.parametrize("true_sigma", [0.05, 0.20, 0.65, 1.20])
    def test_round_trip_recovery(self, option_type, S, true_sigma):
        K, T, r, q = 100.0, 0.75, 0.04, 0.015
        mkt_price = bs_price(S, K, T, r, true_sigma, option_type, q)
        recovered = implied_volatility(mkt_price, S, K, T, r, option_type, q)
        assert abs(recovered - true_sigma) < 1e-6

    def test_bisection_fallback_handles_extreme_otm_low_vega(self):
        # Deep OTM option where initial Newton guess has near-zero Vega
        S, K, T, r, true_sigma = 60.0, 150.0, 0.25, 0.05, 0.55
        mkt_price = bs_price(S, K, T, r, true_sigma, "call")
        info = implied_volatility_details(mkt_price, S, K, T, r, "call")
        assert info["converged"] is True
        assert abs(float(info["iv"]) - true_sigma) < 1e-5

    def test_invalid_prices_and_boundaries_raise(self):
        S, K, T, r = 100.0, 100.0, 1.0, 0.05
        lower, upper = no_arbitrage_bounds(S, K, T, r, "call")

        # Below no-arbitrage lower bound
        with pytest.raises(ValueError, match="below no-arbitrage lower bound"):
            implied_volatility(lower - 0.5, S, K, T, r, "call")

        # At or above no-arbitrage upper bound
        with pytest.raises(ValueError, match="upper bound"):
            implied_volatility(upper + 0.1, S, K, T, r, "call")

        # Zero time to expiration
        with pytest.raises(ValueError, match="T <= 0"):
            implied_volatility(5.0, S, K, 0.0, r, "call")

    def test_invalid_solver_parameters_raise(self):
        S, K, T, r = 100.0, 100.0, 1.0, 0.05
        mkt_price = bs_price(S, K, T, r, 0.20, "call")

        for bad_tol in (0.0, -1e-6, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="tol"):
                implied_volatility_details(mkt_price, S, K, T, r, "call", tol=bad_tol)

        for bad_iter in (0, -5, True):
            with pytest.raises(ValueError, match="max_iter"):
                implied_volatility_details(mkt_price, S, K, T, r, "call", max_iter=bad_iter)

        for bad_low, bad_high in (
            (0.0, 5.0),
            (-0.1, 5.0),
            (0.5, 0.5),
            (1.0, 0.5),
            (1e-8, float("inf")),
            (float("nan"), 5.0),
        ):
            with pytest.raises(ValueError, match="vol_low"):
                implied_volatility_details(
                    mkt_price, S, K, T, r, "call", vol_low=bad_low, vol_high=bad_high
                )
