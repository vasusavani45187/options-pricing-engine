"""
implied_volatility.py
=====================
Implied volatility solver using safeguarded Newton-Raphson with bisection
fallback, explicit no-arbitrage validation, and convergence diagnostics.
"""

from __future__ import annotations

import math
from typing import Dict

from src.black_scholes import bs_price, no_arbitrage_bounds, validate_option_inputs
from src.greeks import vega


def implied_volatility_details(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    q: float = 0.0,
    tol: float = 1e-8,
    max_iter: int = 100,
    vol_low: float = 1e-8,
    vol_high: float = 5.0,
) -> Dict[str, float | int | str | bool]:
    """
    Recover implied volatility using hybrid Newton-Raphson + bisection fallback.

    Raises ValueError on invalid inputs, T <= 0, or prices violating
    no-arbitrage bounds.
    """
    opt = validate_option_inputs(S, K, T, r, 0.2, option_type, q)
    if T <= 0.0:
        raise ValueError(f"Implied volatility is undefined for T <= 0, got T={T}.")
    if not math.isfinite(market_price):
        raise ValueError(f"market_price must be finite, got {market_price}.")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"tol must be finite and > 0, got {tol}.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter}.")
    if not (math.isfinite(vol_low) and math.isfinite(vol_high) and 0.0 < vol_low < vol_high):
        raise ValueError(
            f"Require finite 0 < vol_low < vol_high, got vol_low={vol_low}, vol_high={vol_high}."
        )

    lower, upper = no_arbitrage_bounds(S, K, T, r, opt, q)
    if market_price < lower - 1e-10:
        raise ValueError(
            f"market_price ({market_price:.6f}) is below no-arbitrage lower bound "
            f"({lower:.6f})."
        )
    if market_price >= upper - 1e-12:
        raise ValueError(
            f"market_price ({market_price:.6f}) is at or above no-arbitrage upper bound "
            f"({upper:.6f}); implied volatility diverges."
        )
    if abs(market_price - lower) <= 1e-10:
        return {
            "iv": 0.0,
            "iterations": 0,
            "method": "boundary_zero_vol",
            "residual": 0.0,
            "converged": True,
        }

    low = vol_low
    high = vol_high

    def f(sig: float) -> float:
        return bs_price(S, K, T, r, sig, opt, q) - market_price

    # Expand upper bracket if needed for extreme OTM / high-vol quotes
    f_low = f(low)
    f_high = f(high)
    while f_high < 0.0 and high < 50.0:
        high *= 2.0
        f_high = f(high)

    if f_low > 0.0 or f_high < 0.0:
        raise ValueError(
            f"Failed to bracket root for market_price={market_price:.6f} in "
            f"[{low}, {high}]."
        )

    # Tight price tolerance so low-vega deep-ITM/OTM options still recover sigma to < 1e-7
    price_tol = min(tol * 1e-4, 1e-13)

    # Manaster-Koehler / Brenner-Subrahmanyam initial guess clipped inside (low, high)
    fwd = S * math.exp((r - q) * T)
    if abs(math.log(fwd / K)) > 1e-6:
        guess = math.sqrt(2.0 * abs(math.log(fwd / K)) / T)
    else:
        guess = math.sqrt(2.0 * math.pi / T) * (market_price / S)
    sigma = min(max(guess, max(low * 10.0, 0.05)), high * 0.8)
    if not (low < sigma < high) or not math.isfinite(sigma):
        sigma = 0.5 * (low + high)

    method_used = "newton_raphson"
    for it in range(1, max_iter + 1):
        val = f(sigma)
        if abs(val) < price_tol:
            return {
                "iv": float(sigma),
                "iterations": it,
                "method": method_used,
                "residual": float(val),
                "converged": True,
            }

        # Tighten bracket
        if val < 0.0:
            low = sigma
        else:
            high = sigma

        vg = vega(S, K, T, r, sigma, q)
        if vg > 1e-14:
            newton_next = sigma - val / vg
            if low < newton_next < high:
                if abs(newton_next - sigma) < tol * 0.1 and abs(val) < tol:
                    return {
                        "iv": float(newton_next),
                        "iterations": it,
                        "method": method_used,
                        "residual": float(f(newton_next)),
                        "converged": True,
                    }
                sigma = newton_next
                continue

        # Safeguarded bisection fallback
        method_used = "hybrid_bisection"
        sigma = 0.5 * (low + high)
        if (high - low) < tol:
            val_mid = f(sigma)
            return {
                "iv": float(sigma),
                "iterations": it,
                "method": method_used,
                "residual": float(val_mid),
                "converged": True,
            }

    raise RuntimeError(
        f"Implied volatility did not converge within {max_iter} iterations "
        f"(last sigma={sigma:.6f}, residual={f(sigma):.2e})."
    )


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    q: float = 0.0,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Return implied volatility as a float."""
    res = implied_volatility_details(
        market_price=market_price,
        S=S,
        K=K,
        T=T,
        r=r,
        option_type=option_type,
        q=q,
        tol=tol,
        max_iter=max_iter,
    )
    return float(res["iv"])
