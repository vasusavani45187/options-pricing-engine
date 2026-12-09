"""
greeks.py
=========
Analytical Black-Scholes-Merton Option Greeks for European calls and puts.

Conventions & Units
-------------------
- delta         : dV / dS (dimensionless, per $1 move in underlying S)
- gamma         : d^2V / dS^2 (per $1^2 move in S)
- theta         : dV / dt in calendar years (typically negative for long options)
- theta_per_day : theta / 365.0 (value decay per calendar day)
- vega          : dV / d(sigma) per 1.0 (100 percentage points) change in sigma
- vega_per_pct  : vega / 100.0 (change per +1 percentage-point = +0.01 in sigma)
- rho           : dV / dr per 1.0 (100 percentage points) change in rate r
- rho_per_pct   : rho / 100.0 (change per +1 percentage-point = +0.01 in r)
"""

from __future__ import annotations

import math
from typing import Dict

from scipy.stats import norm

from src.black_scholes import d1_d2, validate_option_inputs


def delta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """Analytical Black-Scholes-Merton Delta (dV/dS)."""
    opt = validate_option_inputs(S, K, T, r, sigma, option_type, q)

    if T == 0.0:
        if opt == "call":
            return 1.0 if S > K else (0.5 if S == K else 0.0)
        return -1.0 if S < K else (-0.5 if S == K else 0.0)

    disc_q = math.exp(-q * T)
    if sigma == 0.0:
        pv_s = S * disc_q
        pv_k = K * math.exp(-r * T)
        if opt == "call":
            return disc_q if pv_s > pv_k else (0.5 * disc_q if pv_s == pv_k else 0.0)
        return -disc_q if pv_s < pv_k else (-0.5 * disc_q if pv_s == pv_k else 0.0)

    d1, _ = d1_d2(S, K, T, r, sigma, q)
    if opt == "call":
        return float(disc_q * norm.cdf(d1))
    return float(disc_q * (norm.cdf(d1) - 1.0))


def gamma(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    """Analytical Black-Scholes-Merton Gamma (d^2V/dS^2, identical for calls and puts)."""
    validate_option_inputs(S, K, T, r, sigma, "call", q)
    if T == 0.0 or sigma == 0.0:
        return 0.0
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    return float(math.exp(-q * T) * norm.pdf(d1) / (S * sigma * math.sqrt(T)))


def theta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """
    Analytical Black-Scholes-Merton Theta (-dV/dT, annualized per year).
    Divide by 365.0 for per-calendar-day decay.
    """
    opt = validate_option_inputs(S, K, T, r, sigma, option_type, q)
    if T == 0.0 or sigma == 0.0:
        return 0.0

    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    term1 = -(S * disc_q * norm.pdf(d1) * sigma) / (2.0 * math.sqrt(T))

    if opt == "call":
        return float(term1 + q * S * disc_q * norm.cdf(d1) - r * K * disc_r * norm.cdf(d2))
    return float(term1 - q * S * disc_q * norm.cdf(-d1) + r * K * disc_r * norm.cdf(-d2))


def vega(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    """
    Analytical Black-Scholes-Merton Vega (dV/dsigma per 1.0 unit change in sigma).
    Divide by 100.0 for change per 1 percentage point (+0.01) in volatility.
    """
    validate_option_inputs(S, K, T, r, sigma, "call", q)
    if T == 0.0 or sigma == 0.0:
        return 0.0
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    return float(S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T))


def rho(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """
    Analytical Black-Scholes-Merton Rho (dV/dr per 1.0 unit change in rate r).
    Divide by 100.0 for change per 1 percentage point (+0.01) in interest rate.
    """
    opt = validate_option_inputs(S, K, T, r, sigma, option_type, q)
    if T == 0.0:
        return 0.0

    disc_r = math.exp(-r * T)
    if sigma == 0.0:
        pv_s = S * math.exp(-q * T)
        pv_k = K * disc_r
        if opt == "call":
            return float(T * pv_k) if pv_s > pv_k else 0.0
        return float(-T * pv_k) if pv_s < pv_k else 0.0

    _, d2 = d1_d2(S, K, T, r, sigma, q)
    if opt == "call":
        return float(K * T * disc_r * norm.cdf(d2))
    return float(-K * T * disc_r * norm.cdf(-d2))


def compute_all_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> Dict[str, float]:
    """Return a dictionary containing all analytical Greeks and standard scaled units."""
    th = theta(S, K, T, r, sigma, option_type, q)
    vg = vega(S, K, T, r, sigma, q)
    rh = rho(S, K, T, r, sigma, option_type, q)
    return {
        "delta": delta(S, K, T, r, sigma, option_type, q),
        "gamma": gamma(S, K, T, r, sigma, q),
        "theta": th,
        "theta_per_day": th / 365.0,
        "vega": vg,
        "vega_per_pct": vg / 100.0,
        "rho": rh,
        "rho_per_pct": rh / 100.0,
    }
