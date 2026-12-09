"""
validation.py
=============
Numerical validation routines comparing analytical pricing, finite-difference
Greeks, put-call parity, no-arbitrage bounds, IV recovery, and model agreement.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.binomial import binomial_price
from src.black_scholes import bs_price, no_arbitrage_bounds, put_call_parity_residual
from src.greeks import compute_all_greeks
from src.implied_volatility import implied_volatility_details
from src.monte_carlo import mc_price


def validate_greeks_vs_finite_difference(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> pd.DataFrame:
    """
    Compare analytical Greeks against central finite-difference approximations.
    """
    analytical = compute_all_greeks(S, K, T, r, sigma, option_type, q)

    ds = max(1e-4 * S, 1e-4)
    dt = max(1e-5 * T, 1e-6)
    dsig = 1e-5
    dr = 1e-5

    p0 = bs_price(S, K, T, r, sigma, option_type, q)
    p_up_s = bs_price(S + ds, K, T, r, sigma, option_type, q)
    p_dn_s = bs_price(S - ds, K, T, r, sigma, option_type, q)

    fd_delta = (p_up_s - p_dn_s) / (2.0 * ds)
    fd_gamma = (p_up_s - 2.0 * p0 + p_dn_s) / (ds * ds)

    # Theta = dV/dt = -dV/dT
    p_up_t = bs_price(S, K, T + dt, r, sigma, option_type, q)
    p_dn_t = bs_price(S, K, max(T - dt, 0.0), r, sigma, option_type, q)
    fd_theta = -(p_up_t - p_dn_t) / (T + dt - max(T - dt, 0.0))

    p_up_sig = bs_price(S, K, T, r, sigma + dsig, option_type, q)
    p_dn_sig = bs_price(S, K, T, r, max(sigma - dsig, 1e-8), option_type, q)
    fd_vega = (p_up_sig - p_dn_sig) / (sigma + dsig - max(sigma - dsig, 1e-8))

    p_up_r = bs_price(S, K, T, r + dr, sigma, option_type, q)
    p_dn_r = bs_price(S, K, T, r - dr, sigma, option_type, q)
    fd_rho = (p_up_r - p_dn_r) / (2.0 * dr)

    pairs = [
        ("delta", analytical["delta"], fd_delta),
        ("gamma", analytical["gamma"], fd_gamma),
        ("theta", analytical["theta"], fd_theta),
        ("vega", analytical["vega"], fd_vega),
        ("rho", analytical["rho"], fd_rho),
    ]
    rows = []
    for name, ana, fd in pairs:
        rows.append({
            "greek": name,
            "analytical": ana,
            "finite_diff": fd,
            "abs_diff": abs(ana - fd),
            "rel_diff": abs(ana - fd) / max(abs(ana), 1e-12),
        })
    return pd.DataFrame(rows)


def evaluate_contract_suite(
    contracts_df: pd.DataFrame,
    binomial_steps: int = 400,
    mc_paths: int = 100_000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Price a DataFrame of synthetic option contracts across Black-Scholes,
    CRR Binomial (European & American), and Antithetic Monte Carlo, and verify
    no-arbitrage bounds, put-call parity, and IV recovery.
    """
    rows = []
    for idx, row in contracts_df.iterrows():
        S = float(row["S"])
        K = float(row["K"])
        T = float(row["T"])
        r = float(row["r"])
        q = float(row.get("q", 0.0))
        sigma = float(row["sigma"])
        opt = str(row["option_type"]).strip().lower()

        bs = bs_price(S, K, T, r, sigma, opt, q)
        lower, upper = no_arbitrage_bounds(S, K, T, r, opt, q)
        bounds_ok = (lower - 1e-10) <= bs <= (upper + 1e-10)

        # Put-call parity check using matching counterpart
        call_p = bs if opt == "call" else bs_price(S, K, T, r, sigma, "call", q)
        put_p = bs if opt == "put" else bs_price(S, K, T, r, sigma, "put", q)
        parity_res = put_call_parity_residual(call_p, put_p, S, K, T, r, q)

        crr_eu = binomial_price(S, K, T, r, sigma, binomial_steps, opt, "european", q)
        crr_am = binomial_price(S, K, T, r, sigma, binomial_steps, opt, "american", q)
        mc_res = mc_price(S, K, T, r, sigma, opt, n_paths=mc_paths, antithetic=True, seed=seed + int(idx), q=q)

        # Recover implied volatility from BS price when T > 0 and sigma > 0
        if T > 0.0 and sigma > 0.0 and lower + 1e-9 < bs < upper - 1e-9:
            iv_info = implied_volatility_details(bs, S, K, T, r, opt, q)
            iv_rec = float(iv_info["iv"])
            iv_err = abs(iv_rec - sigma)
        else:
            iv_rec = float("nan")
            iv_err = float("nan")

        greeks = compute_all_greeks(S, K, T, r, sigma, opt, q)

        rows.append({
            "contract_id": row.get("contract_id", f"OPT_{idx+1}"),
            "option_type": opt,
            "S": S,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "sigma": sigma,
            "bs_price": bs,
            "crr_european": crr_eu,
            "crr_american": crr_am,
            "mc_anti_price": float(mc_res["price"]),
            "mc_anti_se": float(mc_res["std_error"]),
            "mc_ci_lower": float(mc_res["ci_lower"]),
            "mc_ci_upper": float(mc_res["ci_upper"]),
            "bounds_ok": bounds_ok,
            "parity_residual": parity_res,
            "iv_recovered": iv_rec,
            "iv_recovery_error": iv_err,
            "delta": greeks["delta"],
            "gamma": greeks["gamma"],
            "theta_per_day": greeks["theta_per_day"],
            "vega_per_pct": greeks["vega_per_pct"],
            "rho_per_pct": greeks["rho_per_pct"],
        })
    return pd.DataFrame(rows)
