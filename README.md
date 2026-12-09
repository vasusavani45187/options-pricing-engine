# Quantitative Options Pricing Engine

A research-oriented, offline-reproducible Python options pricing and numerical validation framework implementing **Black–Scholes–Merton (BSM)**, **Analytical Greeks**, **Implied Volatility (Newton–Raphson + Safeguarded Bisection)**, **Cox–Ross–Rubinstein (CRR) Binomial Trees (European & American)**, and **Risk-Neutral Monte Carlo Simulation with Antithetic Variates**.

> **Data Disclaimer:** All contracts in `data/sample_options.csv` are **synthetic** example inputs created for numerical validation and model comparison. No external market data or paid APIs are required.

---

## 1. Mathematical Foundations & Equations

### 1.1 Black–Scholes–Merton (European Options with Continuous Dividend Yield $q$)
Under risk-neutral Geometric Brownian Motion ($dS_t = (r - q) S_t\,dt + \sigma S_t\,dW_t$):

$$d_1 = \frac{\ln(S/K) + (r - q + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

$$C = S e^{-qT}\Phi(d_1) - K e^{-rT}\Phi(d_2), \qquad P = K e^{-rT}\Phi(-d_2) - S e^{-qT}\Phi(-d_1)$$

**Put–Call Parity:**
$$C - P = S e^{-qT} - K e^{-rT}$$

**No-Arbitrage Bounds:**
$$\max(0,\, S e^{-qT} - K e^{-rT}) \le C \le S e^{-qT}, \qquad \max(0,\, K e^{-rT} - S e^{-qT}) \le P \le K e^{-rT}$$

**Boundary Cases Handled Explicitly:**
- $T = 0$: exact intrinsic payoff $\max(S - K, 0)$ / $\max(K - S, 0)$.
- $\sigma = 0, T > 0$: discounted deterministic forward payoff $\max(S e^{-qT} - K e^{-rT}, 0)$ / $\max(K e^{-rT} - S e^{-qT}, 0)$.

### 1.2 Analytical Greeks & Unit Conventions

| Greek | Definition | Raw Unit (returned by `delta`, `vega`, etc.) | Practitioner Scaled Unit (`compute_all_greeks`) |
|---|---|---|---|
| **Delta ($\Delta$)** | $\partial V / \partial S$ | Per $\$1$ move in $S$ | Same |
| **Gamma ($\Gamma$)** | $\partial^2 V / \partial S^2$ | Per $\$1^2$ move in $S$ | Same |
| **Theta ($\Theta$)** | $\partial V / \partial t = -\partial V / \partial T$ | Annualized (per 1.0 year) | `theta_per_day = theta / 365.0` |
| **Vega ($\mathcal{V}$)** | $\partial V / \partial \sigma$ | Per $1.0$ ($100\%$) change in $\sigma$ | `vega_per_pct = vega / 100.0` (per $+1\%$ vol) |
| **Rho ($\rho$)** | $\partial V / \partial r$ | Per $1.0$ ($100\%$) change in $r$ | `rho_per_pct = rho / 100.0` (per $+1\%$ rate) |

### 1.3 Implied Volatility Solver
Solves $V_{\text{BSM}}(\sigma) - V_{\text{mkt}} = 0$ after validating $T > 0$, strict no-arbitrage bounds, and finite solver parameters (`tol > 0`, `max_iter >= 1`, `0 < vol_low < vol_high`):
- Uses a Manaster–Koehler / Brenner–Subrahmanyam initial guess clipped inside a dynamically expanded bracket $[\sigma_{\text{low}}, \sigma_{\text{high}}]$.
- Takes **Newton–Raphson** steps whenever $\mathcal{V} > 10^{-14}$ and the iterate remains strictly inside the bracket; falls back to **safeguarded bisection** otherwise.
- Enforces tight price tolerance ($\min(10^{-4}\text{tol}, 10^{-13})$) so low-vega deep-ITM/OTM options recover $\sigma$ accurately.

### 1.4 Cox–Ross–Rubinstein (CRR) Binomial Tree
With $N$ steps of size $\Delta t = T/N$:
$$u = e^{\sigma\sqrt{\Delta t}}, \qquad d = \frac{1}{u}, \qquad p = \frac{e^{(r - q)\Delta t} - d}{u - d}$$
- Checks $0 < p < 1$ explicitly.
- **European:** vectorized backward induction $V_{i,j} = e^{-r\Delta t}\big(p V_{i+1,j+1} + (1-p)V_{i+1,j}\big)$.
- **American:** early exercise check $V_{i,j} = \max\big(V_{i,j}^{\text{cont}},\, \text{Intrinsic}(S_{i,j})\big)$ at every node.

### 1.5 Monte Carlo Simulation (Antithetic Variates)
Simulates $S_T = S_0 \exp\big((r - q - \tfrac{1}{2}\sigma^2)T + \sigma\sqrt{T}Z\big)$, $Z \sim \mathcal{N}(0, 1)$, using `np.random.default_rng(seed)`:
- When `antithetic=True`, `n_paths` must be an even integer $\ge 4$ (so at least 2 antithetic pairs exist for finite standard error; `2` or odd counts raise `ValueError`), and convergence tables explicitly record `mc_std_effective_paths` and `mc_anti_effective_paths`.
- Standard error is computed across pair-averaged payoffs $Y_i = \tfrac{1}{2}\big(h(S_T(+Z_i)) + h(S_T(-Z_i))\big)$ so negative correlation between $+Z_i$ and $-Z_i$ is captured in the $95\%$ confidence interval $\hat{V} \pm 1.96 \cdot \text{SE}$.

---

## 2. Model Assumptions & Limitations

- **Constant Volatility & Rates:** BSM, CRR, and GBM assume constant $\sigma$, $r$, and $q$, log-normal terminal prices, continuous frictionless trading, and no jump risk or stochastic volatility.
- **Discrete-Time Approximation:** CRR exhibits $O(1/N)$ odd-even oscillation around BSM; Monte Carlo converges at $O(1/\sqrt{N})$ and is restricted here to European payoffs (American Monte Carlo requires regression methods such as Longstaff–Schwartz).
- **Notebook Execution:** `notebooks/options_pricing_analysis.ipynb` is provided as an interactive walkthrough template; its cells have not been interactively executed inside a Jupyter kernel (requires `jupyter` outside minimal `requirements.txt`).

---

## 3. Project Structure

```
02_Options_Pricing/
├── data/
│   └── sample_options.csv              # Synthetic example contracts
├── notebooks/
│   └── options_pricing_analysis.ipynb  # Interactive walkthrough
├── results/
│   ├── charts/                         # 8 Matplotlib PNG figures (01-08)
│   └── metrics/                        # 5 CSV validation & convergence tables
├── src/
│   ├── __init__.py
│   ├── black_scholes.py                # BSM pricing, parity, bounds
│   ├── greeks.py                       # Analytical Greeks & scaled units
│   ├── implied_volatility.py           # Hybrid Newton-Raphson + bisection
│   ├── binomial.py                     # Vectorized CRR (European & American)
│   ├── monte_carlo.py                  # GBM Monte Carlo + antithetic variates
│   ├── validation.py                   # FD Greeks & multi-model validation
│   └── visualization.py                # Chart generation
├── tests/                              # 54 pytest unit tests
│   ├── test_black_scholes.py
│   ├── test_greeks.py
│   ├── test_implied_volatility.py
│   ├── test_binomial.py
│   └── test_monte_carlo.py
├── .gitignore
├── requirements.txt
├── run_analysis.py                     # End-to-end test + CSV + chart runner
└── README.md
```

---

## 4. Installation & Execution (Clean Environment)

```powershell
# Create and activate a clean virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install minimal dependencies
pip install -r requirements.txt

# Run unit tests only
python -m pytest tests/ -v

# Run full pipeline (tests + CSV metrics + 8 charts, offline)
python run_analysis.py
```

---

## 5. Verified Outputs & Convergence Results

### 5.1 Synthetic Sample Contracts (`results/metrics/model_comparison.csv`)
Selected examples ($N=400$ CRR steps, $100{,}000$ antithetic MC paths, `seed=42`):

| Contract | Type | BSM | CRR European | CRR American | Antithetic MC ($\pm$ SE) | IV Recovery Err |
|---|---|---:|---:|---:|---:|---:|
| `SYN_ATM_CALL` | call | 10.4506 | 10.4456 | 10.4456 | 10.4673 ($\pm 0.0331$) | `0.00e+00` |
| `SYN_ATM_PUT` | put | 5.5735 | 5.5685 | 6.0884 | 5.5819 ($\pm 0.0209$) | `0.00e+00` |
| `SYN_ITM_PUT` | put | 18.2645 | 18.2608 | 20.3629 | 18.2626 ($\pm 0.0109$) | `3.33e-16` |
| `SYN_DIV_CALL` | call | 24.3887 | 24.3874 | 25.5004 | 24.4609 ($\pm 0.0288$) | `4.44e-16` |

### 5.2 CRR Binomial Convergence (`S=100, K=100, T=1, r=5%, sigma=20%, BSM=10.4506`)
- `N = 10` steps: `10.2534` (abs error `0.1972`)
- `N = 100` steps: `10.4306` (abs error `0.0200`)
- `N = 400` steps: `10.4456` (abs error `0.0050`)
- `N = 1000` steps: `10.4486` (abs error `0.0020`)

### 5.3 Monte Carlo Antithetic Variance Reduction (`S=100, K=100, T=1, r=5%, sigma=20%`)
- At `N = 100,000` paths: Standard MC SE = `0.0462` vs. Antithetic MC SE = `0.0326` (**~2.01x** variance reduction).
- At `N = 250,000` paths: Antithetic MC price = `10.5019` (SE = `0.0209`, 95% CI `[10.4610, 10.5428]`).

### 5.4 Analytical vs. Finite-Difference Greeks
All 5 analytical Greeks for both calls and puts match central finite differences to `< 1e-8` absolute error (`results/metrics/greeks_validation.csv`).
