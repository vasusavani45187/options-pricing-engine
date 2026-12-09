"""
monte_carlo.py
==============
Risk-neutral Geometric Brownian Motion (GBM) Monte Carlo pricer for European
calls and puts with antithetic variates, standard errors, and 95% confidence
intervals.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.black_scholes import bs_price, validate_option_inputs

Z_95 = 1.959963984540054  # 97.5th percentile of N(0, 1)


def mc_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    n_paths: int = 50_000,
    antithetic: bool = True,
    seed: Optional[int] = 42,
    q: float = 0.0,
) -> Dict[str, float | int | bool]:
    """
    Price a European option via risk-neutral GBM Monte Carlo simulation.

    When *antithetic* is True, *n_paths* total terminal draws are evaluated
    as n_pairs = n_paths // 2 antithetic pairs (+Z, -Z), and standard error
    is computed across pair-averaged discounted payoffs so negative correlation
    between +Z and -Z is properly reflected in the confidence interval.
    """
    opt = validate_option_inputs(S, K, T, r, sigma, option_type, q)
    if isinstance(n_paths, bool) or not isinstance(n_paths, int) or n_paths < 2:
        raise ValueError(f"n_paths must be an integer >= 2, got {n_paths}.")
    if antithetic and (n_paths < 4 or n_paths % 2 != 0):
        raise ValueError(
            f"n_paths must be an even integer >= 4 when antithetic=True, got {n_paths}."
        )

    if T == 0.0 or sigma == 0.0:
        exact = bs_price(S, K, T, r, sigma, opt, q)
        return {
            "price": exact,
            "std_error": 0.0,
            "ci_lower": exact,
            "ci_upper": exact,
            "n_paths": n_paths,
            "antithetic": antithetic,
        }

    rng = np.random.default_rng(seed)
    disc = math.exp(-r * T)
    drift = (r - q - 0.5 * sigma * sigma) * T
    vol_sqrt_t = sigma * math.sqrt(T)

    def _payoff(spot_t: np.ndarray) -> np.ndarray:
        if opt == "call":
            return np.maximum(spot_t - K, 0.0)
        return np.maximum(K - spot_t, 0.0)

    if antithetic:
        n_pairs = n_paths // 2
        z = rng.standard_normal(n_pairs)
        s_plus = S * np.exp(drift + vol_sqrt_t * z)
        s_minus = S * np.exp(drift - vol_sqrt_t * z)
        pv_samples = 0.5 * disc * (_payoff(s_plus) + _payoff(s_minus))
        effective_paths = 2 * n_pairs
    else:
        z = rng.standard_normal(n_paths)
        s_t = S * np.exp(drift + vol_sqrt_t * z)
        pv_samples = disc * _payoff(s_t)
        effective_paths = n_paths

    price = float(np.mean(pv_samples))
    std_err = float(np.std(pv_samples, ddof=1) / math.sqrt(len(pv_samples)))
    ci_lower = price - Z_95 * std_err
    ci_upper = price + Z_95 * std_err

    return {
        "price": price,
        "std_error": std_err,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "n_paths": int(effective_paths),
        "antithetic": antithetic,
    }


def mc_convergence_table(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    path_counts: Iterable[int],
    option_type: str = "call",
    seed: int = 42,
    q: float = 0.0,
) -> pd.DataFrame:
    """
    Compare Standard MC vs Antithetic MC convergence and standard errors
    against analytical Black-Scholes across increasing path counts.
    """
    bs_bench = bs_price(S, K, T, r, sigma, option_type, q)
    rows: List[dict] = []
    for idx, n in enumerate(path_counts):
        res_std = mc_price(
            S, K, T, r, sigma, option_type, n_paths=int(n),
            antithetic=False, seed=seed + idx, q=q,
        )
        res_anti = mc_price(
            S, K, T, r, sigma, option_type, n_paths=int(n),
            antithetic=True, seed=seed + idx, q=q,
        )
        se_std = float(res_std["std_error"])
        se_anti = float(res_anti["std_error"])
        rows.append({
            "n_paths": int(res_anti["n_paths"]),
            "mc_std_effective_paths": int(res_std["n_paths"]),
            "mc_anti_effective_paths": int(res_anti["n_paths"]),
            "bs_price": bs_bench,
            "mc_std_price": float(res_std["price"]),
            "mc_std_se": se_std,
            "mc_std_ci_lower": float(res_std["ci_lower"]),
            "mc_std_ci_upper": float(res_std["ci_upper"]),
            "mc_std_abs_error": abs(float(res_std["price"]) - bs_bench),
            "mc_anti_price": float(res_anti["price"]),
            "mc_anti_se": se_anti,
            "mc_anti_ci_lower": float(res_anti["ci_lower"]),
            "mc_anti_ci_upper": float(res_anti["ci_upper"]),
            "mc_anti_abs_error": abs(float(res_anti["price"]) - bs_bench),
            "variance_reduction_ratio": (se_std / se_anti) ** 2 if se_anti > 0 else float("nan"),
        })
    return pd.DataFrame(rows)
