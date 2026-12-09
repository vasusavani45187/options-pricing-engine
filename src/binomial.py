"""
binomial.py
===========
Cox-Ross-Rubinstein (CRR) binomial tree model for European and American
options with continuous dividend yield.
"""

from __future__ import annotations

import math
from typing import Iterable, List

import numpy as np
import pandas as pd

from src.black_scholes import bs_price, validate_option_inputs


def binomial_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    steps: int = 200,
    option_type: str = "call",
    exercise: str = "european",
    q: float = 0.0,
) -> float:
    """
    Price a European or American call/put using a vectorized CRR binomial tree.

    Parameters
    ----------
    S, K, T, r, sigma, q : standard BSM parameters
    steps       : number of binomial time steps (N >= 1)
    option_type : 'call' or 'put'
    exercise    : 'european' or 'american'
    """
    opt = validate_option_inputs(S, K, T, r, sigma, option_type, q)
    ex = exercise.strip().lower()
    if ex not in ("european", "american"):
        raise ValueError(f"exercise must be 'european' or 'american', got {exercise!r}.")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an integer >= 1, got {steps}.")

    if T == 0.0:
        return max(S - K, 0.0) if opt == "call" else max(K - S, 0.0)

    if sigma == 0.0:
        if ex == "european":
            return bs_price(S, K, T, r, 0.0, opt, q)
        # Deterministic path under sigma == 0: check immediate vs holding at each step
        dt = T / steps
        times = np.arange(steps + 1) * dt
        spot_path = S * np.exp((r - q) * times)
        intrinsic_path = (
            np.maximum(spot_path - K, 0.0)
            if opt == "call"
            else np.maximum(K - spot_path, 0.0)
        )
        discounted = intrinsic_path * np.exp(-r * times)
        return float(np.max(discounted))

    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)

    if not (0.0 < p < 1.0):
        raise ValueError(
            f"Risk-neutral probability p={p:.6f} outside (0, 1); increase steps "
            f"(current steps={steps}) so dt is smaller."
        )

    # Terminal asset prices at step N: S * u^j * d^(N-j), j = 0..N
    j = np.arange(steps + 1)
    spot_T = S * (u ** j) * (d ** (steps - j))
    if opt == "call":
        values = np.maximum(spot_T - K, 0.0)
    else:
        values = np.maximum(K - spot_T, 0.0)

    # Vectorized backward induction
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if ex == "american":
            j_i = np.arange(i + 1)
            spot_i = S * (u ** j_i) * (d ** (i - j_i))
            intrinsic = np.maximum(spot_i - K, 0.0) if opt == "call" else np.maximum(K - spot_i, 0.0)
            values = np.maximum(values, intrinsic)

    return float(values[0])


def binomial_convergence_table(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    step_counts: Iterable[int],
    option_type: str = "call",
    q: float = 0.0,
) -> pd.DataFrame:
    """
    Compare European CRR binomial prices against analytical Black-Scholes
    across a sequence of step counts, plus American CRR prices.
    """
    bs_bench = bs_price(S, K, T, r, sigma, option_type, q)
    rows: List[dict] = []
    for n in step_counts:
        eu = binomial_price(S, K, T, r, sigma, int(n), option_type, "european", q)
        am = binomial_price(S, K, T, r, sigma, int(n), option_type, "american", q)
        rows.append({
            "steps": int(n),
            "bs_price": bs_bench,
            "binomial_european": eu,
            "abs_error": abs(eu - bs_bench),
            "rel_error": abs(eu - bs_bench) / bs_bench if bs_bench > 0 else 0.0,
            "binomial_american": am,
            "early_exercise_premium": am - eu,
        })
    return pd.DataFrame(rows)
