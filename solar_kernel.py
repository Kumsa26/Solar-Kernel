"""
solar_kernel.py
================================================================================
Radial sensitivity of a numerical solar interior model to localized
opacity perturbations.

Builds an n=3 polytropic baseline calibrated to solar mass and radius,
integrates the radiative transport equation inward from the surface
under Kramers' opacity, then perturbs the opacity locally with a
Gaussian bump at a grid of radii to assemble the 2D temperature
sensitivity kernel K_T(r, r0). Performs a linearity check at half
amplitude and a convergence check at three grid resolutions.

Reproduces all numerical results and figures (fig_baseline.png,
fig_kernel.png, fig_cross.png) cited in the senior project report.

Author      : Kumsa Damessie G. (UGR/6370/15)
Advisor     : Dr. Negessa Tilahu S.
Department  : Department of Physics, Addis Ababa University
Date        : May 2026
License     : MIT
Dependencies: numpy, scipy, matplotlib

Run with:
    python solar_kernel.py

Outputs (written to current directory):
    fig_baseline.png   -- baseline density and temperature
    fig_kernel.png     -- 2D sensitivity kernel heatmap
    fig_cross.png      -- kernel cross-sections at three radii
    results.txt        -- numerical summary (central values, kernel max,
                          linearity and convergence diagnostics)
================================================================================
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# ---- Physical constants (CGS units) ----------------------------------------
G       = 6.6743e-8     # gravitational constant [cm^3 g^-1 s^-2]
C_LIGHT = 2.998e10      # speed of light [cm/s]
A_RAD   = 7.566e-15     # radiation constant [erg cm^-3 K^-4]
K_B     = 1.381e-16     # Boltzmann constant [erg/K]
M_H     = 1.673e-24     # hydrogen atom mass [g]
M_SUN   = 1.989e33      # solar mass [g]
R_SUN   = 6.96e10       # solar radius [cm]
L_SUN   = 3.828e33      # solar luminosity [erg/s]
MU      = 0.62          # mean molecular weight, fully ionized solar mix


# ---- Lane-Emden solver ------------------------------------------------------
def solve_lane_emden(n=3):
    """Integrate Lane-Emden for index n; return interpolated theta, phi, xi_1."""
    def rhs(xi, y):
        theta, phi = y
        return [phi / xi**2, -xi**2 * max(theta, 0.0)**n]
    sol = solve_ivp(rhs, (1e-6, 8.0), [1.0, 0.0],
                    dense_output=True, rtol=1e-10, atol=1e-12, max_step=0.01)
    xi_1 = brentq(lambda xi: sol.sol(xi)[0], 6.0, 7.5)
    return sol, xi_1


# ---- Build polytropic baseline calibrated to (M_sun, R_sun) -----------------
def build_baseline(N_r=400):
    """Return r_grid, rho_interp, m_interp, T_surf, central values."""
    sol_le, xi_1 = solve_lane_emden(n=3)
    phi_1 = sol_le.sol(xi_1)[1]                                 # = xi_1^2 * theta'(xi_1)
    alpha = R_SUN / xi_1                                         # length scale [cm]
    rho_c = M_SUN / (4.0 * np.pi * alpha**3 * abs(phi_1))        # central density
    P_c   = np.pi * G * rho_c**2 * alpha**2                      # n=3 polytrope
    T_c   = P_c * MU * M_H / (rho_c * K_B)                       # ideal gas EOS

    r_grid    = np.linspace(0.01 * R_SUN, 0.999 * R_SUN, N_r)
    xi_grid   = r_grid / alpha
    theta_arr = np.array([max(sol_le.sol(xi)[0], 0.0) for xi in xi_grid])
    phi_arr   = np.array([sol_le.sol(xi)[1] for xi in xi_grid])
    rho_grid  = rho_c * theta_arr**3
    m_grid    = 4 * np.pi * alpha**3 * rho_c * np.abs(phi_arr)
    T_poly    = T_c * theta_arr                                  # polytropic T

    rho_interp = interp1d(r_grid, rho_grid, bounds_error=False,
                          fill_value=(rho_grid[0], rho_grid[-1]))
    m_interp   = interp1d(r_grid, m_grid, bounds_error=False,
                          fill_value=(m_grid[0], m_grid[-1]))
    return dict(r_grid=r_grid, rho_grid=rho_grid, m_grid=m_grid,
                T_poly=T_poly, rho_interp=rho_interp, m_interp=m_interp,
                rho_c=rho_c, P_c=P_c, T_c=T_c, xi_1=xi_1)


# ---- Opacity (Kramers') with optional Gaussian perturbation -----------------
def opacity(rho, T, kappa_0, r=None, eps=0.0, r0=None, sigma=None):
    """Kramers' opacity kappa_0 * rho * T^-3.5 with localized Gaussian bump."""
    base = kappa_0 * rho * T**(-3.5)
    if eps == 0.0 or r0 is None:
        return base
    bump = eps * np.exp(-(r - r0)**2 / (2.0 * sigma**2))
    return base * (1.0 + bump)


# ---- Radiative transport: integrate T(r) inward from surface ----------------
def solve_temperature(base, kappa_0, eps=0.0, r0=None, sigma=None):
    """Integrate dT/dr inward from T(R) = T_surf; return T on r_grid."""
    r_grid = base['r_grid']
    rho_interp, m_interp = base['rho_interp'], base['m_interp']

    def dTdr(r, T_arr):
        T = T_arr[0]
        rho = float(rho_interp(r))
        L   = L_SUN * float(m_interp(r)) / M_SUN     # L(r) ~ enclosed mass fraction
        kap = opacity(rho, T, kappa_0, r=r, eps=eps, r0=r0, sigma=sigma)
        return [-3.0 * kap * rho * L /
                (16.0 * np.pi * A_RAD * C_LIGHT * r**2 * T**3)]

    T_surf = base['T_poly'][-1]
    sol = solve_ivp(dTdr, (r_grid[-1], r_grid[0]), [T_surf],
                    t_eval=r_grid[::-1], rtol=1e-8, atol=1e-2, method='RK45')
    return sol.y[0][::-1]                            # ascending in r


# ---- Build sensitivity kernel ------------------------------------------------
def build_kernel(base, kappa_0, r0_grid, sigma, eps):
    """Return K_T[i,j] = (T_pert(r_i; r0_j) - T_baseline(r_i)) / eps."""
    T_base = solve_temperature(base, kappa_0)
    K = np.zeros((len(base['r_grid']), len(r0_grid)))
    for j, r0 in enumerate(r0_grid):
        T_p = solve_temperature(base, kappa_0, eps=eps, r0=r0, sigma=sigma)
        K[:, j] = (T_p - T_base) / eps
    return K, T_base


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":

    # -- Build baseline at default resolution --------------------------------
    base = build_baseline(N_r=400)
    kappa_0 = 1.0 / (base['rho_c'] * base['T_c']**(-3.5))         # kappa(rho_c, T_c) = 1

    # -- Sensitivity kernel parameters ---------------------------------------
    N_pert  = 15
    r0_grid = np.linspace(0.10, 0.90, N_pert) * R_SUN
    sigma_p = 0.05 * R_SUN
    eps_p   = 0.05

    K_T, T_base = build_kernel(base, kappa_0, r0_grid, sigma_p, eps_p)

    # -- Linearity check at half amplitude -----------------------------------
    K_half, _ = build_kernel(base, kappa_0, r0_grid, sigma_p, eps=0.025)
    lin_dev   = (np.max(np.abs(K_T - K_half)) /
                 np.max(np.abs(K_T))) * 100.0      # percent

    # -- Convergence check: rerun at N_r = 200 and N_r = 800 -----------------
    base_lo = build_baseline(N_r=200)
    base_hi = build_baseline(N_r=800)
    k0_lo = 1.0 / (base_lo['rho_c'] * base_lo['T_c']**(-3.5))
    k0_hi = 1.0 / (base_hi['rho_c'] * base_hi['T_c']**(-3.5))
    j_mid = N_pert // 2                            # cross-section at r0 ~ 0.5 R_sun
    K_lo, _ = build_kernel(base_lo, k0_lo, r0_grid, sigma_p, eps_p)
    K_hi, _ = build_kernel(base_hi, k0_hi, r0_grid, sigma_p, eps_p)
    cs_400  = K_T [:, j_mid]
    cs_800  = K_hi[:, j_mid]
    # Compare on a common grid by interpolation to N_r = 400
    cs_800_on_400 = np.interp(base['r_grid'], base_hi['r_grid'], cs_800)
    conv_dev = (np.max(np.abs(cs_400 - cs_800_on_400)) /
                np.max(np.abs(cs_400))) * 100.0    # percent

    # -- Locate kernel maximum -----------------------------------------------
    i_max, j_max = np.unravel_index(np.argmax(np.abs(K_T)), K_T.shape)
    K_max = K_T[i_max, j_max]

    # -- Figure 1: baseline profiles -----------------------------------------
    r_norm = base['r_grid'] / R_SUN
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(r_norm, base['rho_grid'], 'b-')
    ax[0].set_xlabel(r'$r / R_\odot$'); ax[0].set_ylabel(r'$\rho$ [g/cm$^3$]')
    ax[0].set_title('Baseline density')
    ax[1].plot(r_norm, T_base / 1e6,        'r-',  label='radiative')
    ax[1].plot(r_norm, base['T_poly'] / 1e6, 'k--', label='polytropic')
    ax[1].set_xlabel(r'$r / R_\odot$'); ax[1].set_ylabel(r'$T$ [$10^6$ K]')
    ax[1].set_title('Baseline temperature'); ax[1].legend()
    plt.tight_layout(); plt.savefig('fig_baseline.png', dpi=150); plt.close()

    # -- Figure 2: kernel heatmap --------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(K_T / 1e5, aspect='auto', origin='lower', cmap='RdBu_r',
                   extent=[r0_grid[0]/R_SUN, r0_grid[-1]/R_SUN,
                           r_norm[0],         r_norm[-1]])
    ax.set_xlabel(r'Perturbation center $r_0 / R_\odot$')
    ax.set_ylabel(r'Response radius $r / R_\odot$')
    ax.set_title(r'Sensitivity kernel $K_T(r, r_0)$ [$10^5$ K per unit $\varepsilon$]')
    plt.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig('fig_kernel.png', dpi=150); plt.close()

    # -- Figure 3: kernel cross-sections -------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for j in [3, 7, 11]:
        ax.plot(r_norm, K_T[:, j] / 1e5,
                label=fr'$r_0/R_\odot = {r0_grid[j]/R_SUN:.2f}$')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel(r'$r / R_\odot$')
    ax.set_ylabel(r'$K_T$ [$10^5$ K per $\varepsilon$]')
    ax.set_title('Kernel cross-sections')
    ax.legend()
    plt.tight_layout(); plt.savefig('fig_cross.png', dpi=150); plt.close()

    # -- Numerical summary written to results.txt ----------------------------
    summary = (
        f"Lane-Emden xi_1               = {base['xi_1']:.5f}   "
        f"(textbook: 6.89685)\n"
        f"Polytrope rho_c               = {base['rho_c']:.2f} g/cm^3   "
        f"(BS05(OP): ~152)\n"
        f"Polytrope P_c                 = {base['P_c']:.3e} dyn/cm^2  "
        f"(BS05(OP): ~2.34e17)\n"
        f"Polytrope T_c                 = {base['T_c']/1e6:.2f} x 10^6 K   "
        f"(BS05(OP): ~15.7)\n"
        f"Opacity normalization kappa_0 = {kappa_0:.3e}\n"
        f"Max |K_T|                     = {abs(K_max)/1e5:.3f} x 10^5 K / eps\n"
        f"  located at r/R = {r_norm[i_max]:.3f}, "
        f"r0/R = {r0_grid[j_max]/R_SUN:.3f}\n"
        f"Linearity deviation (eps=0.025 vs 0.05) = {lin_dev:.2f} %\n"
        f"Convergence deviation (N_r=400 vs 800)  = {conv_dev:.2f} %\n"
    )
    with open('results.txt', 'w') as f:
        f.write(summary)
    print(summary)
    print("Figures saved: fig_baseline.png, fig_kernel.png, fig_cross.png")
    print("Numerical summary saved: results.txt")
