"""
visualization.py
================
Publication-quality Matplotlib charts for options pricing, Greeks,
and numerical convergence diagnostics.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.binomial import binomial_price
from src.black_scholes import bs_price
from src.greeks import compute_all_greeks


CALL_COLOR = "#2563EB"
PUT_COLOR = "#DC2626"
ACCENT_COLOR = "#16A34A"
NEUTRAL_COLOR = "#4B5563"


def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_price_vs_spot(
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    sigma: float = 0.20,
    q: float = 0.0,
    output_path: Path = Path("results/charts/01_price_vs_spot.png"),
) -> None:
    spots = np.linspace(50.0, 150.0, 120)
    calls = [bs_price(float(s), K, T, r, sigma, "call", q) for s in spots]
    puts = [bs_price(float(s), K, T, r, sigma, "put", q) for s in spots]
    intrinsic_c = np.maximum(spots - K, 0.0)
    intrinsic_p = np.maximum(K - spots, 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(spots, calls, color=CALL_COLOR, lw=2, label="Call Price (BSM)")
    ax1.plot(spots, intrinsic_c, color=NEUTRAL_COLOR, ls="--", lw=1.2, label="Intrinsic max(S-K, 0)")
    ax1.axvline(K, color="black", ls=":", lw=1)
    ax1.set_title("European Call vs Spot Price")
    ax1.set_xlabel("Spot Price S ($)")
    ax1.set_ylabel("Option Price ($)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(spots, puts, color=PUT_COLOR, lw=2, label="Put Price (BSM)")
    ax2.plot(spots, intrinsic_p, color=NEUTRAL_COLOR, ls="--", lw=1.2, label="Intrinsic max(K-S, 0)")
    ax2.axvline(K, color="black", ls=":", lw=1)
    ax2.set_title("European Put vs Spot Price")
    ax2.set_xlabel("Spot Price S ($)")
    ax2.set_ylabel("Option Price ($)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(f"Black-Scholes Option Price vs Underlying Spot (K={K}, T={T}, r={r:.1%}, sigma={sigma:.0%})", fontweight="bold")
    plt.tight_layout()
    _save(fig, output_path)


def plot_price_vs_volatility(
    S: float = 100.0,
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    q: float = 0.0,
    output_path: Path = Path("results/charts/02_price_vs_volatility.png"),
) -> None:
    vols = np.linspace(0.01, 0.80, 100)
    calls = [bs_price(S, K, T, r, float(v), "call", q) for v in vols]
    puts = [bs_price(S, K, T, r, float(v), "put", q) for v in vols]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(vols * 100, calls, color=CALL_COLOR, lw=2, label="Call")
    ax.plot(vols * 100, puts, color=PUT_COLOR, lw=2, ls="--", label="Put")
    ax.set_title(f"Option Price vs Volatility (S={S}, K={K}, T={T}, r={r:.1%})", fontweight="bold")
    ax.set_xlabel("Volatility (%)")
    ax.set_ylabel("Option Price ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_price_vs_time(
    S: float = 100.0,
    K: float = 100.0,
    r: float = 0.05,
    sigma: float = 0.20,
    q: float = 0.0,
    output_path: Path = Path("results/charts/03_price_vs_time.png"),
) -> None:
    times = np.linspace(0.01, 2.5, 100)
    calls = [bs_price(S, K, float(t), r, sigma, "call", q) for t in times]
    puts = [bs_price(S, K, float(t), r, sigma, "put", q) for t in times]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(times, calls, color=CALL_COLOR, lw=2, label="Call")
    ax.plot(times, puts, color=PUT_COLOR, lw=2, ls="--", label="Put")
    ax.set_title(f"Option Price vs Time to Expiration (S={S}, K={K}, r={r:.1%}, sigma={sigma:.0%})", fontweight="bold")
    ax.set_xlabel("Time to Expiration T (years)")
    ax.set_ylabel("Option Price ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_price_vs_rate(
    S: float = 100.0,
    K: float = 100.0,
    T: float = 1.0,
    sigma: float = 0.20,
    q: float = 0.0,
    output_path: Path = Path("results/charts/04_price_vs_rate.png"),
) -> None:
    rates = np.linspace(0.0, 0.12, 100)
    calls = [bs_price(S, K, T, float(rt), sigma, "call", q) for rt in rates]
    puts = [bs_price(S, K, T, float(rt), sigma, "put", q) for rt in rates]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rates * 100, calls, color=CALL_COLOR, lw=2, label="Call (Positive Rho)")
    ax.plot(rates * 100, puts, color=PUT_COLOR, lw=2, ls="--", label="Put (Negative Rho)")
    ax.set_title(f"Option Price vs Risk-Free Interest Rate (S={S}, K={K}, T={T}, sigma={sigma:.0%})", fontweight="bold")
    ax.set_xlabel("Risk-Free Rate (%)")
    ax.set_ylabel("Option Price ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_greeks_vs_spot(
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    sigma: float = 0.20,
    q: float = 0.0,
    output_path: Path = Path("results/charts/05_greeks_vs_spot.png"),
) -> None:
    spots = np.linspace(60.0, 140.0, 120)
    g_calls = [compute_all_greeks(float(s), K, T, r, sigma, "call", q) for s in spots]
    g_puts = [compute_all_greeks(float(s), K, T, r, sigma, "put", q) for s in spots]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    specs = [
        ("delta", "Delta (dV/dS)"),
        ("gamma", "Gamma (d2V/dS2)"),
        ("theta_per_day", "Theta (per calendar day)"),
        ("vega_per_pct", "Vega (per +1% vol)"),
        ("rho_per_pct", "Rho (per +1% rate)"),
    ]
    for ax, (key, title) in zip(axes.flat[:5], specs):
        ax.plot(spots, [g[key] for g in g_calls], color=CALL_COLOR, lw=2, label="Call")
        ax.plot(spots, [g[key] for g in g_puts], color=PUT_COLOR, lw=2, ls="--", label="Put")
        ax.axvline(K, color="black", ls=":", lw=0.9)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Spot Price S ($)")
        ax.legend()
        ax.grid(alpha=0.3)

    axes.flat[5].axis("off")
    fig.suptitle(f"Analytical Option Greeks vs Spot Price (K={K}, T={T}, r={r:.1%}, sigma={sigma:.0%})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, output_path)


def plot_binomial_convergence(
    conv_df: pd.DataFrame,
    output_path: Path = Path("results/charts/06_binomial_convergence.png"),
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    bs_val = float(conv_df["bs_price"].iloc[0])
    ax1.plot(conv_df["steps"], conv_df["binomial_european"], marker="o", ms=3, color=CALL_COLOR, label="CRR European")
    ax1.axhline(bs_val, color=PUT_COLOR, ls="--", lw=1.8, label=f"Black-Scholes ({bs_val:.4f})")
    ax1.set_title("CRR Binomial Convergence to Black-Scholes")
    ax1.set_xlabel("Tree Steps (N)")
    ax1.set_ylabel("Option Price ($)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.loglog(conv_df["steps"], conv_df["abs_error"], marker="o", ms=3, color=ACCENT_COLOR, label="|CRR - BSM|")
    ax2.set_title("Absolute Pricing Error (Log-Log)")
    ax2.set_xlabel("Tree Steps (N)")
    ax2.set_ylabel("Absolute Error ($)")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)

    fig.suptitle("Cox-Ross-Rubinstein Binomial Tree Convergence Analysis", fontweight="bold")
    plt.tight_layout()
    _save(fig, output_path)


def plot_monte_carlo_convergence(
    mc_df: pd.DataFrame,
    output_path: Path = Path("results/charts/07_monte_carlo_convergence.png"),
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    bs_val = float(mc_df["bs_price"].iloc[0])
    x = mc_df["n_paths"]

    ax1.errorbar(
        x, mc_df["mc_std_price"],
        yerr=1.96 * mc_df["mc_std_se"],
        fmt="o-", capsize=3, color=PUT_COLOR, alpha=0.75, label="Standard MC (+/-95% CI)"
    )
    ax1.errorbar(
        x, mc_df["mc_anti_price"],
        yerr=1.96 * mc_df["mc_anti_se"],
        fmt="s-", capsize=3, color=CALL_COLOR, label="Antithetic MC (+/-95% CI)"
    )
    ax1.axhline(bs_val, color="black", ls="--", lw=1.5, label=f"Black-Scholes ({bs_val:.4f})")
    ax1.set_xscale("log")
    ax1.set_title("MC Price Convergence & 95% Confidence Intervals")
    ax1.set_xlabel("Simulation Paths (N)")
    ax1.set_ylabel("Option Price ($)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.loglog(x, mc_df["mc_std_se"], "o-", color=PUT_COLOR, label="Standard MC SE")
    ax2.loglog(x, mc_df["mc_anti_se"], "s-", color=CALL_COLOR, label="Antithetic MC SE")
    ax2.set_title("Standard Error Decay (O(1/sqrt(N)))")
    ax2.set_xlabel("Simulation Paths (N)")
    ax2.set_ylabel("Standard Error ($)")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)

    fig.suptitle("Monte Carlo Convergence & Antithetic Variance Reduction", fontweight="bold")
    plt.tight_layout()
    _save(fig, output_path)


def plot_european_vs_american(
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    sigma: float = 0.25,
    q_call: float = 0.04,
    steps: int = 250,
    output_path: Path = Path("results/charts/08_european_vs_american.png"),
) -> None:
    spots = np.linspace(60.0, 140.0, 41)
    eu_puts = [binomial_price(float(s), K, T, r, sigma, steps, "put", "european", 0.0) for s in spots]
    am_puts = [binomial_price(float(s), K, T, r, sigma, steps, "put", "american", 0.0) for s in spots]
    eu_calls = [binomial_price(float(s), K, T, r, sigma, steps, "call", "european", q_call) for s in spots]
    am_calls = [binomial_price(float(s), K, T, r, sigma, steps, "call", "american", q_call) for s in spots]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(spots, am_puts, color=PUT_COLOR, lw=2, label="American Put (q=0%)")
    ax1.plot(spots, eu_puts, color=CALL_COLOR, lw=2, ls="--", label="European Put (q=0%)")
    ax1.fill_between(spots, eu_puts, am_puts, color=PUT_COLOR, alpha=0.15, label="Early-Exercise Premium")
    ax1.set_title("Put Option: Early-Exercise Premium (q=0%)")
    ax1.set_xlabel("Spot Price S ($)")
    ax1.set_ylabel("Option Price ($)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(spots, am_calls, color=ACCENT_COLOR, lw=2, label=f"American Call (q={q_call:.0%})")
    ax2.plot(spots, eu_calls, color=CALL_COLOR, lw=2, ls="--", label=f"European Call (q={q_call:.0%})")
    ax2.fill_between(spots, eu_calls, am_calls, color=ACCENT_COLOR, alpha=0.15, label="Early-Exercise Premium")
    ax2.set_title(f"Call Option with Dividends (q={q_call:.0%})")
    ax2.set_xlabel("Spot Price S ($)")
    ax2.set_ylabel("Option Price ($)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(f"European vs American Option Pricing (CRR N={steps}, K={K}, T={T}, r={r:.1%}, sigma={sigma:.0%})", fontweight="bold")
    plt.tight_layout()
    _save(fig, output_path)
