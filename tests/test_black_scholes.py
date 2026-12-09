"""Unit tests for Black-Scholes-Merton pricing, parity, bounds, monotonicity, and boundaries."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.black_scholes import bs_price, no_arbitrage_bounds, put_call_parity_residual


class TestBlackScholesPricing:
    def test_reference_atm_call_and_put(self):
        # Standard textbook reference: S=100, K=100, T=1, r=0.05, sigma=0.20, q=0
        call = bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "call", q=0.0)
        put = bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "put", q=0.0)
        assert abs(call - 10.450583572185565) < 1e-10
        assert abs(put - 5.573526022256971) < 1e-10

    def test_put_call_parity_with_dividends(self):
        for S, K, T, r, q, sig in [
            (100.0, 100.0, 1.0, 0.05, 0.00, 0.20),
            (115.0, 100.0, 0.75, 0.04, 0.03, 0.30),
            (85.0, 110.0, 2.0, 0.02, 0.05, 0.25),
        ]:
            c = bs_price(S, K, T, r, sig, "call", q)
            p = bs_price(S, K, T, r, sig, "put", q)
            res = put_call_parity_residual(c, p, S, K, T, r, q)
            assert abs(res) < 1e-11

    def test_no_arbitrage_bounds(self):
        for opt in ("call", "put"):
            for S in (70.0, 100.0, 130.0):
                p = bs_price(S, 100.0, 1.0, 0.05, 0.25, opt, q=0.02)
                low, high = no_arbitrage_bounds(S, 100.0, 1.0, 0.05, opt, q=0.02)
                assert low - 1e-12 <= p <= high + 1e-12

    def test_monotonicity_in_spot_strike_and_vol(self):
        # Call increases with S, decreases with K, increases with sigma
        assert bs_price(105, 100, 1.0, 0.05, 0.2, "call") > bs_price(100, 100, 1.0, 0.05, 0.2, "call")
        assert bs_price(100, 95, 1.0, 0.05, 0.2, "call") > bs_price(100, 100, 1.0, 0.05, 0.2, "call")
        assert bs_price(100, 100, 1.0, 0.05, 0.3, "call") > bs_price(100, 100, 1.0, 0.05, 0.2, "call")

        # Put decreases with S, increases with K, increases with sigma
        assert bs_price(95, 100, 1.0, 0.05, 0.2, "put") > bs_price(100, 100, 1.0, 0.05, 0.2, "put")
        assert bs_price(100, 105, 1.0, 0.05, 0.2, "put") > bs_price(100, 100, 1.0, 0.05, 0.2, "put")
        assert bs_price(100, 100, 1.0, 0.05, 0.3, "put") > bs_price(100, 100, 1.0, 0.05, 0.2, "put")

    def test_boundary_zero_time_and_zero_volatility(self):
        # T == 0 -> intrinsic
        assert bs_price(110.0, 100.0, 0.0, 0.05, 0.2, "call") == 10.0
        assert bs_price(90.0, 100.0, 0.0, 0.05, 0.2, "call") == 0.0
        assert bs_price(90.0, 100.0, 0.0, 0.05, 0.2, "put") == 10.0
        assert bs_price(110.0, 100.0, 0.0, 0.05, 0.2, "put") == 0.0

        # sigma == 0 -> discounted deterministic forward
        expected_c = max(100.0 * math.exp(-0.02 * 1.0) - 95.0 * math.exp(-0.05 * 1.0), 0.0)
        assert abs(bs_price(100.0, 95.0, 1.0, 0.05, 0.0, "call", q=0.02) - expected_c) < 1e-12
        assert bs_price(90.0, 100.0, 1.0, 0.05, 0.0, "call", q=0.0) == 0.0

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            bs_price(-10.0, 100.0, 1.0, 0.05, 0.2, "call")
        with pytest.raises(ValueError):
            bs_price(100.0, 0.0, 1.0, 0.05, 0.2, "call")
        with pytest.raises(ValueError):
            bs_price(100.0, 100.0, -0.1, 0.05, 0.2, "call")
        with pytest.raises(ValueError):
            bs_price(100.0, 100.0, 1.0, 0.05, -0.2, "call")
        with pytest.raises(ValueError):
            bs_price(100.0, 100.0, 1.0, 0.05, 0.2, "straddle")
