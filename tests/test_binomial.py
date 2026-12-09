"""Unit tests for Cox-Ross-Rubinstein binomial pricing (European & American)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.binomial import binomial_convergence_table, binomial_price
from src.black_scholes import bs_price


class TestBinomialPricing:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_european_converges_to_black_scholes(self, option_type):
        S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.25, 0.02
        bs = bs_price(S, K, T, r, sigma, option_type, q)
        crr_500 = binomial_price(S, K, T, r, sigma, steps=500, option_type=option_type, exercise="european", q=q)
        assert abs(crr_500 - bs) < 0.015

    def test_convergence_error_decreases_with_steps(self):
        df = binomial_convergence_table(100.0, 100.0, 1.0, 0.05, 0.20, [25, 100, 400], "call")
        assert df["abs_error"].iloc[-1] < df["abs_error"].iloc[0]

    def test_american_at_least_european(self):
        # American put (q=0) strictly > European put when ITM
        eu_put = binomial_price(80.0, 100.0, 1.0, 0.05, 0.25, steps=200, option_type="put", exercise="european", q=0.0)
        am_put = binomial_price(80.0, 100.0, 1.0, 0.05, 0.25, steps=200, option_type="put", exercise="american", q=0.0)
        assert am_put > eu_put

        # American call with q=0 equals European call (no early exercise optimal)
        eu_call = binomial_price(120.0, 100.0, 1.0, 0.05, 0.25, steps=200, option_type="call", exercise="european", q=0.0)
        am_call = binomial_price(120.0, 100.0, 1.0, 0.05, 0.25, steps=200, option_type="call", exercise="american", q=0.0)
        assert abs(am_call - eu_call) < 1e-10

        # American call with q=0.05 > European call when deep ITM
        eu_div_call = binomial_price(130.0, 100.0, 1.0, 0.04, 0.20, steps=200, option_type="call", exercise="european", q=0.05)
        am_div_call = binomial_price(130.0, 100.0, 1.0, 0.04, 0.20, steps=200, option_type="call", exercise="american", q=0.05)
        assert am_div_call > eu_div_call

    def test_invalid_steps_and_exercise_raise(self):
        with pytest.raises(ValueError):
            binomial_price(100, 100, 1.0, 0.05, 0.2, steps=0)
        with pytest.raises(ValueError):
            binomial_price(100, 100, 1.0, 0.05, 0.2, steps=10, exercise="bermudan")
