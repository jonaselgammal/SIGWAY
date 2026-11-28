"""Generate light- and dark-mode, transparent SVG figures for the docs example
pages. Run with the env python:

    python scripts/generate_doc_figures.py

Figures land in docs/assets/images/figures/{name}_{light,dark}.svg and are
embedded in the markdown example pages with Material's #only-light /
#only-dark suffixes.
"""

# Global imports
import os
import warnings
from typing import Any

import jax


import jax.numpy as jnp
import matplotlib
from matplotlib.typing import RcKeyType
from cycler import cycler

import matplotlib.pyplot as plt

# Local imports
from sigway.spectrum import OmegaGW
from sigway.integrators import GaussLegendreIntegrator
from sigway.kernels import RadiationKernel, InstantEMDKernel, ConstantWKernel
from sigway.perturbations import AnalyticPerturbations
from sigway.single_field import SingleFieldPerturbations
from sigway.binned_pzeta import Binned_P_zeta

matplotlib.use("Agg")
warnings.simplefilter("ignore")

# update jax to 64-bit mode
jax.config.update("jax_enable_x64", True)


OUT = "docs/assets/images/figures"
os.makedirs(OUT, exist_ok=True)

THEMES = {
    "light": dict(fg="#20305f", cycle=["#2a6c9c", "#c23047", "#20305f"]),
    "dark": dict(fg="#c7cde4", cycle=["#6aa8f0", "#ec7a89", "#c7cde4"]),
}


def render(plotfn, base, themed=False):
    """Render plotfn(ax) once per theme; themed=True calls plotfn(ax, theme)."""
    for theme, cfg in THEMES.items():
        rc: dict[RcKeyType, Any] = {
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "axes.edgecolor": cfg["fg"],
            "axes.labelcolor": cfg["fg"],
            "xtick.color": cfg["fg"],
            "ytick.color": cfg["fg"],
            "text.color": cfg["fg"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=cfg["cycle"]),
            "font.size": 12,
        }
        with plt.rc_context(rc):
            fig, ax = plt.subplots(figsize=(6.6, 3.8))
            plotfn(ax, theme) if themed else plotfn(ax)
            fig.savefig(
                f"{OUT}/{base}_{theme}.svg",
                transparent=True,
                bbox_inches="tight",
            )
            plt.close(fig)
    print("rendered", base)


# ---- simple example data ----
def pzeta_lognormal(k, logAs, logDelta, logks):
    As, Delta, ks = 10.0**logAs, 10.0**logDelta, 10.0**logks
    return (
        As
        / (jnp.sqrt(2 * jnp.pi) * Delta)
        * jnp.exp(-0.5 / Delta**2 * jnp.log(k / ks) ** 2)
    )


params = (-2.5, -0.30103, -2.0)
k = jnp.geomspace(1e-4, 1e0, 400)
pz = pzeta_lognormal(k, *params)

model = OmegaGW(
    AnalyticPerturbations(pzeta_lognormal, ("logAs", "logDelta", "logks")),
    RadiationKernel(),
)
f = jnp.geomspace(1e-5, 1e-1, 200)
omega = model(f, *params)

render(
    lambda ax: (
        ax.loglog(k, pz),
        ax.set_xlabel("$k$"),
        ax.set_ylabel(r"$\mathcal{P}_\zeta(k)$"),
    ),
    "simple_pzeta",
)
render(
    lambda ax: (
        ax.loglog(f, omega),
        ax.set_xlabel("$f$ [Hz]"),
        ax.set_ylabel(r"$\Omega_{\mathrm{GW}}\,h^2$"),
    ),
    "simple_omega",
)


# ---- advanced: single-field P_zeta ----
def usr_potential(phi, a, lam, v, nfac):
    b = (1 + nfac) * (1 - a**2 / 3 + a**2 / 3 * (9 / (2 * a**2) - 1) ** (2 / 3))
    x = phi / v
    return (
        lam
        * v**4
        / 12
        * x**2
        * (6 - 4 * a * x + 3 * x**2)
        / (1 + b * x**2) ** 2
    )


usr_pert = SingleFieldPerturbations(
    usr_potential,
    ("a", "lam", "v", "nfac"),
    phi0=3.0,
    N_CMB_to_end=58.0,
)
usr_params = (0.71224, 1.47312e-06, 0.19689, 1.86902e-05)
kk = jnp.geomspace(1e-5, 10.0, 200)
pz_usr = usr_pert(kk, *usr_params)
render(
    lambda ax: (
        ax.loglog(kk, pz_usr),
        ax.set_xlabel("$k$"),
        ax.set_ylabel(r"$\mathcal{P}_\zeta(k)$"),
    ),
    "adv_pzeta_usr",
)

# ---- binned: the same signal for different numbers of bins ----
BIN_COLORS = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500"],
}
nbins_list = (10, 20, 50, 100)
theta_b = (-2.0, jnp.log10(0.5), jnp.log10(2 * jnp.pi * 3e-3))
f_b = jnp.geomspace(1e-4, 1e-1, 200)
exact_b = OmegaGW(
    AnalyticPerturbations(pzeta_lognormal, ("logAs", "logDelta", "logks")),
    RadiationKernel(norm="RD"),
)(f_b, *theta_b)
binned_b = {}
for n in nbins_list:
    bm = Binned_P_zeta("binned", "Binned", nbins=n)
    centres = bm.fp * jnp.sqrt(bm.fp[1] / bm.fp[0])
    amps = jnp.log10(pzeta_lognormal(centres, *theta_b))
    binned_b[n] = bm(f_b, *amps)


def plot_binned(ax, theme):
    for n, c in zip(nbins_list, BIN_COLORS[theme]):
        ax.loglog(f_b, binned_b[n], color=c, lw=1.6, label=f"{n} bins")
    ax.loglog(
        f_b, exact_b, color=THEMES[theme]["fg"], lw=1.2, ls="--", label="exact"
    )
    ax.set_ylim(exact_b.max() * 1e-4, exact_b.max() * 3)
    ax.set_xlabel("$f$ [Hz]")
    ax.set_ylabel(r"$\Omega_{\mathrm{GW}}\,h^2$")
    ax.legend(frameon=False)


render(plot_binned, "binned_nbins", themed=True)


# ---- advanced: eMD ----
def pzeta_flat_cutoff(k, As, kmax):
    return jnp.heaviside(kmax - k, 1.0) * As


emd_model = OmegaGW(
    AnalyticPerturbations(
        pzeta_flat_cutoff, ("As", "kmax"), nonsmooth_params=("kmax",)
    ),
    InstantEMDKernel(),
    GaussLegendreIntegrator(k_max=lambda k, As, kmax, etaR: kmax),
)
f_emd = jnp.geomspace(2.1e-9, 5e-2, 350)
om_emd = emd_model(f_emd, As=2.1e-9, kmax=0.06, etaR=2000.0)
render(
    lambda ax: (
        ax.loglog(f_emd, om_emd),
        ax.set_xlabel("$f$ [Hz]"),
        ax.set_ylabel(r"$\Omega_{\mathrm{GW}}\,h^2$"),
    ),
    "adv_emd",
)

# ---- advanced: sensitivities ----
jac = model.jacobian(f, list(params))


def plot_sens(ax):
    for i, name in enumerate(model.parameter_names):
        ax.semilogx(f, jac[:, i] / omega, label=name)
    ax.axhline(0, lw=0.6, color="#8a8fa3")
    ax.set_xlabel("$f$ [Hz]")
    ax.set_ylabel(r"$\partial \ln \Omega_{\mathrm{GW}} / \partial\theta$")
    ax.legend(frameon=False)


render(plot_sens, "adv_sensitivity")

# ---- constant w ----
w_model = OmegaGW(
    AnalyticPerturbations(pzeta_lognormal, ("logAs", "logDelta", "logks")),
    ConstantWKernel(k_ref=10.0 ** params[2]),
)
f_w = jnp.geomspace(1e-5, 2e-2, 300)
w_values = (0.15, 1.0 / 3.0, 0.7)


def plot_w(ax):
    for w in w_values:
        ax.loglog(f_w, w_model(f_w, *params, w), label=f"$w = {w:.2g}$")
    ax.set_xlabel("$f$ [Hz]")
    ax.set_ylabel(r"$\Omega_{\mathrm{GW}}\,h^2$")
    ax.legend(frameon=False)


render(plot_w, "constw_spectra")

# ---- finite transition (needs the SIGWKernels extension) ----
try:
    import sigw_kernels
except ImportError:
    print("sigw_kernels not installed; skipping the finite-transition figure")
else:
    from sigway.kernels import FiniteTransitionKernel

    T_R, k_max_t, k_piv_t = 1e2, 450.0, 5.82e-11
    eta_R = sigw_kernels.T_R_to_eta_R(T_R)
    C_Hz = sigw_kernels.k_to_freq_Hz(1.0)

    def pzeta_cut(k, A_s):
        kt = k * eta_R / (2.0 * jnp.pi * C_Hz)
        return jnp.where(kt <= k_max_t, A_s * (kt / k_piv_t) ** (-0.03), 0.0)

    ft_model = OmegaGW(
        AnalyticPerturbations(pzeta_cut, ("A_s",)),
        FiniteTransitionKernel(transfer_rtol=3e-4),
        GaussLegendreIntegrator(
            k_max=k_max_t * 2.0 * jnp.pi * C_Hz / eta_R, n_near=30, n_far=10
        ),
    )
    f_ft = jnp.geomspace(1e-5, 0.999 * 2 * k_max_t * C_Hz / eta_R, 120)
    ft_curves = {b: ft_model(f_ft, 2.1e-9, b, T_R) for b in (100.0, 500.0)}

    def plot_ft(ax):
        for beta, om in ft_curves.items():
            ax.loglog(f_ft, om, label=rf"$\tilde\beta = {beta:g}$")
        ax.set_xlabel("$f$ [Hz]")
        ax.set_ylabel(r"$\Omega_{\mathrm{GW}}\,h^2$")
        ax.legend(frameon=False)

    render(plot_ft, "finite_transition")
print("done")
