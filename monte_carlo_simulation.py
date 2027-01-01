"""
Volatility-Uncertainty Dynamics in Financial Markets
Monte Carlo Simulation — Yugandhar Aphale
VIT Pune, CSE (Data Science)

Simulates stock price trajectories using Geometric Brownian Motion (GBM)
across four market regimes and a volatility sweep experiment.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')          # remove this line if running in Jupyter/IDE
import matplotlib.pyplot as plt
import os

# ── Output folder ────────────────────────────────────────────────────────────
os.makedirs('figures', exist_ok=True)

# ── Random seed (for reproducibility) ────────────────────────────────────────
np.random.seed(42)


# ═════════════════════════════════════════════════════════════════════════════
# BASELINE PARAMETERS  (held constant across all experiments)
# ═════════════════════════════════════════════════════════════════════════════
S0      = 100       # Initial stock price ($)
mu      = 0.08      # Annual drift (expected return) — 8% per year
T       = 1.0       # Time horizon — 1 year
N       = 252       # Number of trading days in one year
dt      = T / N     # Time step size (≈ 0.00397 years per day)
n_paths = 200       # Number of independent simulation paths


# ═════════════════════════════════════════════════════════════════════════════
# CORE FUNCTION 1: GBM Simulation
# ═════════════════════════════════════════════════════════════════════════════
def simulate_gbm(S0, mu, sigma, N, dt, n_paths,
                 crash=False, crash_time=None, crash_pct=0.0):
    """
    Simulate n_paths stock price trajectories using Geometric Brownian Motion.

    Discrete-time GBM formula (one step):
        S(t+dt) = S(t) * exp( (mu - 0.5*sigma^2)*dt  +  sigma*sqrt(dt)*Z )

    where Z ~ N(0,1) is a fresh standard normal random draw each step.

    Parameters
    ----------
    S0         : float  — initial stock price
    mu         : float  — annual drift (expected return)
    sigma      : float  — annual volatility
    N          : int    — number of time steps
    dt         : float  — size of each time step (years)
    n_paths    : int    — number of independent paths to simulate
    crash      : bool   — whether to apply a sudden price drop
    crash_time : int    — time step index at which the crash occurs
    crash_pct  : float  — fraction of price lost instantly (e.g. 0.30 = 30% drop)

    Returns
    -------
    S : ndarray of shape (n_paths, N+1)
        Each row is one simulated price path, starting at S0.
    """
    S = np.zeros((n_paths, N + 1))
    S[:, 0] = S0

    for t in range(1, N + 1):
        Z = np.random.standard_normal(n_paths)   # one random draw per path
        S[:, t] = S[:, t-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt           # drift term (with Ito correction)
            + sigma * np.sqrt(dt) * Z             # diffusion (random shock) term
        )
        # Apply crash shock at the specified time step
        if crash and crash_time == t:
            S[:, t] *= (1 - crash_pct)

    return S


# ═════════════════════════════════════════════════════════════════════════════
# CORE FUNCTION 2: Uncertainty Index (UI)
# ═════════════════════════════════════════════════════════════════════════════
def uncertainty_index(S):
    """
    Compute the Uncertainty Index for a set of simulated paths.

    UI = sigma_terminal / mean_terminal
       = std(S[:, -1]) / mean(S[:, -1])

    This is the Coefficient of Variation (CV) of terminal prices.
    It is dimensionless, so it is comparable across regimes with
    different mean price levels.

    Parameters
    ----------
    S : ndarray of shape (n_paths, N+1)

    Returns
    -------
    ui   : float — Uncertainty Index
    mean : float — mean terminal price
    std  : float — std dev of terminal prices
    """
    terminal = S[:, -1]
    mean = terminal.mean()
    std  = terminal.std(ddof=1)
    ui   = std / mean
    return ui, mean, std


# ═════════════════════════════════════════════════════════════════════════════
# HELPER: Consistent figure styling
# ═════════════════════════════════════════════════════════════════════════════
def make_fig(figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('#cccccc')
    ax.tick_params(colors='#444444')
    for label in [ax.yaxis.label, ax.xaxis.label, ax.title]:
        label.set_color('#333333')
    return fig, ax


# ═════════════════════════════════════════════════════════════════════════════
# HELPER: Plot paths + distribution for one regime
# ═════════════════════════════════════════════════════════════════════════════
def plot_regime(S, t_axis,
                color_path, color_mean, color_hist,
                title_paths, title_dist, fname_paths, fname_dist,
                crash_time_idx=None):
    """Plot trajectory fan (Fig A) and terminal distribution histogram (Fig B)."""

    # — Paths figure —
    fig, ax = make_fig()
    for i in range(min(80, S.shape[0])):
        ax.plot(t_axis, S[i], alpha=0.25, linewidth=0.7, color=color_path)
    ax.plot(t_axis, S.mean(axis=0), color=color_mean, linewidth=2, label='Mean Path')
    if crash_time_idx is not None:
        ax.axvline(t_axis[crash_time_idx], color='black', linewidth=1.5,
                   linestyle=':', label=f'Crash (t={t_axis[crash_time_idx]:.2f})')
    ax.set_xlabel('Time (Years)')
    ax.set_ylabel('Asset Price ($)')
    ax.set_title(title_paths, fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f'figures/{fname_paths}', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved figures/{fname_paths}')

    # — Distribution figure —
    terminal = S[:, -1]
    ui, mean, std = uncertainty_index(S)
    fig, ax = make_fig()
    ax.hist(terminal, bins=35, color=color_hist, edgecolor='white', linewidth=0.5)
    ax.axvline(mean, color=color_mean, linewidth=2, linestyle='--',
               label=f'Mean = ${mean:.1f}  |  UI = {ui:.4f}')
    ax.set_xlabel('Final Asset Price ($)')
    ax.set_ylabel('Frequency')
    ax.set_title(title_dist, fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f'figures/{fname_dist}', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved figures/{fname_dist}')

    return ui, mean, std


# ═════════════════════════════════════════════════════════════════════════════
# TIME AXIS  (shared by all path plots)
# ═════════════════════════════════════════════════════════════════════════════
t_axis = np.linspace(0, T, N + 1)


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 — Low Volatility  (σ = 0.05)
# ═════════════════════════════════════════════════════════════════════════════
print('\n── Experiment 1: Low Volatility ─────────────────────')
sigma_low = 0.05
S_low = simulate_gbm(S0, mu, sigma_low, N, dt, n_paths)
ui_low, mean_low, std_low = plot_regime(
    S_low, t_axis,
    color_path='#2196F3', color_mean='#0D47A1', color_hist='#42A5F5',
    title_paths=f'Figure 1. Stock Price Paths — Low Volatility (σ = {sigma_low})',
    title_dist= f'Figure 2. Terminal Price Distribution — Low Volatility (σ = {sigma_low})',
    fname_paths='fig1_low_vol_paths.png',
    fname_dist= 'fig2_low_vol_dist.png'
)
print(f'  σ={sigma_low} | Mean=${mean_low:.2f} | Std=${std_low:.2f} | UI={ui_low:.4f}')


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 — Moderate Volatility  (σ = 0.20)
# ═════════════════════════════════════════════════════════════════════════════
print('\n── Experiment 2: Moderate Volatility ────────────────')
sigma_mod = 0.20
S_mod = simulate_gbm(S0, mu, sigma_mod, N, dt, n_paths)
ui_mod, mean_mod, std_mod = plot_regime(
    S_mod, t_axis,
    color_path='#FF9800', color_mean='#E65100', color_hist='#FFA726',
    title_paths=f'Figure 3. Stock Price Paths — Moderate Volatility (σ = {sigma_mod})',
    title_dist= f'Figure 4. Terminal Price Distribution — Moderate Volatility (σ = {sigma_mod})',
    fname_paths='fig3_mod_vol_paths.png',
    fname_dist= 'fig4_mod_vol_dist.png'
)
print(f'  σ={sigma_mod} | Mean=${mean_mod:.2f} | Std=${std_mod:.2f} | UI={ui_mod:.4f}')


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 — High Volatility  (σ = 0.40)
# ═════════════════════════════════════════════════════════════════════════════
print('\n── Experiment 3: High Volatility ────────────────────')
sigma_high = 0.40
S_high = simulate_gbm(S0, mu, sigma_high, N, dt, n_paths)
ui_high, mean_high, std_high = plot_regime(
    S_high, t_axis,
    color_path='#F44336', color_mean='#B71C1C', color_hist='#EF5350',
    title_paths=f'Figure 5. Stock Price Paths — High Volatility (σ = {sigma_high})',
    title_dist= f'Figure 6. Terminal Price Distribution — High Volatility (σ = {sigma_high})',
    fname_paths='fig5_high_vol_paths.png',
    fname_dist= 'fig6_high_vol_dist.png'
)
print(f'  σ={sigma_high} | Mean=${mean_high:.2f} | Std=${std_high:.2f} | UI={ui_high:.4f}')


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 4 — Market Crash  (σ = 0.25, λ = 0.30 at t = 0.40)
# ═════════════════════════════════════════════════════════════════════════════
print('\n── Experiment 4: Market Crash ───────────────────────')
sigma_crash = 0.25
crash_pct   = 0.30                      # 30% instantaneous price drop
crash_day   = round(0.40 * N)          # day 101 of 252  (t ≈ 0.40 years)

S_crash = simulate_gbm(S0, mu, sigma_crash, N, dt, n_paths,
                        crash=True, crash_time=crash_day, crash_pct=crash_pct)
ui_crash, mean_crash, std_crash = plot_regime(
    S_crash, t_axis,
    color_path='#9C27B0', color_mean='#4A148C', color_hist='#AB47BC',
    title_paths=f'Figure 7. Market Crash Simulation (σ={sigma_crash}, λ={crash_pct})',
    title_dist= f'Figure 8. Terminal Price Distribution — Post-Crash',
    fname_paths='fig7_crash_paths.png',
    fname_dist= 'fig8_crash_dist.png',
    crash_time_idx=crash_day
)
print(f'  σ={sigma_crash}, λ={crash_pct} | Mean=${mean_crash:.2f} | '
      f'Std=${std_crash:.2f} | UI={ui_crash:.4f}')


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 5 — Volatility Sweep  (σ from 0.02 to 0.60, 30 points)
# ═════════════════════════════════════════════════════════════════════════════
print('\n── Experiment 5: Volatility Sweep ───────────────────')

sweep_sigmas  = np.linspace(0.02, 0.60, 30)
sweep_uis     = []

for sigma in sweep_sigmas:
    # Use 500 paths for the sweep so each UI estimate is more precise
    S_sweep = simulate_gbm(S0, mu, sigma, N, dt, n_paths=500)
    ui, _, _ = uncertainty_index(S_sweep)
    sweep_uis.append(ui)
    print(f'  σ = {sigma:.3f}  →  UI = {ui:.4f}')

sweep_uis = np.array(sweep_uis)

# Linear regression: UI ≈ slope * σ + intercept
coeffs    = np.polyfit(sweep_sigmas, sweep_uis, deg=1)
slope, intercept = coeffs
fit_line  = np.polyval(coeffs, sweep_sigmas)

# R² (coefficient of determination)
ss_res = np.sum((sweep_uis - fit_line) ** 2)
ss_tot = np.sum((sweep_uis - sweep_uis.mean()) ** 2)
r2     = 1 - ss_res / ss_tot

print(f'\n  Linear fit:  UI = {slope:.4f} * σ + ({intercept:.4f})')
print(f'  R² = {r2:.4f}')

# — Figure 9: Sweep plot —
fig, ax = make_fig()
ax.scatter(sweep_sigmas, sweep_uis,
           color='#1565C0', s=45, zorder=5, label='Simulated UI')
ax.plot(sweep_sigmas, fit_line,
        color='#F44336', linewidth=2, linestyle='--',
        label=f'Linear Fit  (slope={slope:.4f}, R²={r2:.4f})')
analytic = np.sqrt(np.expm1(sweep_sigmas**2 * T))
ax.plot(sweep_sigmas, analytic,
        color='green', linewidth=1.5, label='Exact analytical GBM CV')
print(f'  Analytical slope = {np.polyfit(sweep_sigmas, analytic, 1)[0]:.4f}')
ax.set_xlabel('Volatility (σ)')
ax.set_ylabel('Uncertainty Index (UI)')
ax.set_title('Figure 9. Volatility–Uncertainty Scaling: Empirical Sweep Results',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('figures/fig9_vol_uncertainty.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved figures/fig9_vol_uncertainty.png')


# ═════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═════════════════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('SUMMARY OF RESULTS')
print('='*60)
print(f"{'Regime':<25} {'σ':>6} {'Mean ($)':>10} {'Std ($)':>10} {'UI':>8}")
print('-'*60)
print(f"{'Low Volatility':<25} {sigma_low:>6.2f} {mean_low:>10.2f} {std_low:>10.2f} {ui_low:>8.4f}")
print(f"{'Moderate Volatility':<25} {sigma_mod:>6.2f} {mean_mod:>10.2f} {std_mod:>10.2f} {ui_mod:>8.4f}")
print(f"{'High Volatility':<25} {sigma_high:>6.2f} {mean_high:>10.2f} {std_high:>10.2f} {ui_high:>8.4f}")
print(f"{'Market Crash':<25} {sigma_crash:>6.2f} {mean_crash:>10.2f} {std_crash:>10.2f} {ui_crash:>8.4f}")
print('='*60)
print(f'\nVolatility Sweep — Linear Fit:')
print(f'  UI = {slope:.4f} × σ + ({intercept:.4f})')
print(f'  R² = {r2:.4f}')
print('\nAll figures saved to ./figures/')
