"""
black_scholes.py
================
Analytical Black-Scholes-Merton pricing for European calls and puts with
continuous dividend yield, explicit boundary handling, put-call parity, and
no-arbitrage bounds.
"""

from __future__ import annotations

import math
from typing import Literal, Tuple

from scipy.stats import norm

OptionType = Literal["call", "put"]


def validate_option_inputs(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str,
    q: float = 0.0,
) -> OptionType:
    """Validate scalar option pricing inputs and normalize option_type."""
    opt = option_type.strip().lower()
    if opt not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")
    if not (math.isfinite(S) and S > 0.0):
        raise ValueError(f"Spot price S must be finite and > 0, got {S}.")
    if not (math.isfinite(K) and K > 0.0):
        raise ValueError(f"Strike price K must be finite and > 0, got {K}.")
    if not (math.isfinite(T) and T >= 0.0):
        raise ValueError(f"Time to expiration T must be finite and >= 0, got {T}.")
    if not math.isfinite(sigma) and sigma >= 0.0:
        raise ValueError(f"Volatility sigma must be finite and >= 0, got {sigma}.")
    if sigma < 0.0 or not math.isfinite(sigma):
        raise ValueError(f"Volatility sigma must be finite and >= 0, got {sigma}.")
    if not math.isfinite(r):
        raise ValueError(f"Interest rate r must be finite, got {r}.")
    if not math.isfinite(q):
        raise ValueError(f"Dividend yield q must be finite, got {q}.")
    return opt  # type: ignore[return-value]


def d1_d2(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> Tuple[float, float]:
    """
    Compute Black-Scholes-Merton d1 and d2 for T > 0 and sigma > 0.
    """
    if T <= 0.0 or sigma <= 0.0:
        raise ValueError("d1_d2 requires T > 0 and sigma > 0.")
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def no_arbitrage_bounds(
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    q: float = 0.0,
) -> Tuple[float, float]:
    """
    Return theoretical (lower_bound, upper_bound) for a European option.

    Call bounds: [max(0, S*exp(-qT) - K*exp(-rT)), S*exp(-qT)]
    Put  bounds: [max(0, K*exp(-rT) - S*exp(-qT)), K*exp(-rT)]
    """
    opt = validate_option_inputs(S, K, T, r, 0.0, option_type, q)
    pv_s = S * math.exp(-q * T)
    pv_k = K * math.exp(-r * T)
    if opt == "call":
        return max(0.0, pv_s - pv_k), pv_s
    return max(0.0, pv_k - pv_s), pv_k


def bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """
    Price a European call or put using the Black-Scholes-Merton formula.

    Handles T == 0 (intrinsic value at expiration) and sigma == 0
    (discounted deterministic forward payoff) explicitly.
    """
    opt = validate_option_inputs(S, K, T, r, sigma, option_type, q)

    if T == 0.0:
        return max(S - K, 0.0) if opt == "call" else max(K - S, 0.0)

    pv_s = S * math.exp(-q * T)
    pv_k = K * math.exp(-r * T)

    if sigma == 0.0:
        return max(pv_s - pv_k, 0.0) if opt == "call" else max(pv_k - pv_s, 0.0)

    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if opt == "call":
        return float(pv_s * norm.cdf(d1) - pv_k * norm.cdf(d2))
    return float(pv_k * norm.cdf(-d2) - pv_s * norm.cdf(-d1))


def put_call_parity_residual(
    call_price: float,
    put_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
) -> float:
    """
    Compute Put-Call Parity residual:
        C - P - (S * exp(-qT) - K * exp(-rT))
    Should equal 0.0 (up to floating-point precision) for European options.
    """
    validate_option_inputs(S, K, T, r, 0.0, "call", q)
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    return float((call_price - put_price) - rhs)
