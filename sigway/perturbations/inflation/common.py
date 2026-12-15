r"""What every Mukhanov-Sasaki solver needs, independent of the model.

ODE-solver settings, the consistency error, and the mapping between comoving
wavenumber $k$, e-folds $N$ and the Hubble rate $H$.
"""

from collections import namedtuple

import jax
from jax import jit
from jax import numpy as jnp
from diffrax import SaveAt

from sigway.constants import CMB_scale_k

jax.config.update("jax_enable_x64", True)


class ConsistencyError(Exception):
    r"""Raised when the model fails a physical self-consistency check.

    Typical causes: the background trajectory produces too few e-folds to
    reach the CMB pivot scale, or the horizon-crossing e-fold $N_k$ is so
    early that there is insufficient room to initialise the Bunch-Davies
    vacuum $N_{\mathrm{sub}}$ e-folds before crossing.
    """


SolverOptions = namedtuple(
    "SolverOptions", ["rtol", "atol", "max_steps", "dt0", "saveat"]
)
SolverOptions.__doc__ = r"""Numerical settings for the adaptive ODE
integrator (diffrax Tsit5).

    One instance is used for the background solver and a separate one for the
    perturbation solver; both are configured via the
    ``background_solver_opts`` and ``perturbation_solver_opts`` arguments of
    [SingleFieldPerturbations][sigway.perturbations.SingleFieldPerturbations].

    Attributes
    ----------
    rtol : float
        Relative error tolerance for the adaptive (PID) step-size controller.
        Tighter values increase accuracy at the cost of more ODE steps.
    atol : float
        Absolute error tolerance for the adaptive step-size controller.
    max_steps : int
        Maximum number of ODE steps allowed before the integrator gives up.
        Increase this for potentials with sharp features or very long
        inflation.
    dt0 : float
        Initial step size in e-folds $\Delta N$.
    saveat : diffrax.SaveAt
        Specification of which solution points to store.  The default
        ``SaveAt(steps=True)`` retains every adaptive step (needed for the
        background); ``SaveAt(t1=True)`` stores only the final value (used
        for the perturbation solver to save memory).
    """


# Default ODE-solver settings, used unless overridden via the
# background_solver_opts / perturbation_solver_opts constructor arguments.  The
# background keeps every adaptive step (needed to interpolate the trajectory);
# the perturbation solver stores only the final mode amplitude to save memory.
DEFAULT_BACKGROUND_OPTS = SolverOptions(
    rtol=1e-8,
    atol=1e-8,
    max_steps=100_000,
    dt0=1e-3,
    saveat=SaveAt(steps=True),
)
DEFAULT_PERTURBATION_OPTS = SolverOptions(
    rtol=1e-6,
    atol=1e-6,
    max_steps=1_000_000,
    dt0=1e-3,
    saveat=SaveAt(t1=True),
)


def _merge_solver_opts(defaults, overrides, label):
    """Apply an ``overrides`` dict on top of a default ``SolverOptions``.

    Returns ``defaults`` with the given fields replaced.  Unknown keys raise a
    ``ValueError`` naming the offending option (``namedtuple._replace`` already
    rejects them; we just wrap it with a clearer message).
    """
    try:
        return defaults._replace(**(overrides or {}))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid options in {label}_solver_opts: {exc}")


@jit
def wavenumber_from_efolds_si_units(N, H, N_CMB, H_CMB):
    r"""
    Convert inflationary e-folds $N$ and Hubble rate $H$ to comoving
    wavenumber $k$.

    Uses the horizon-crossing relation
    $k = k_\mathrm{CMB}\,(H/H_\mathrm{CMB})\,e^{N - N_\mathrm{CMB}}$,
    where $k_\mathrm{CMB} = 0.05\,\mathrm{Mpc}^{-1}$ converted to SI units
    ($\mathrm{s}^{-1}$).

    Parameters
    ----------
    N : array_like
        Inflationary e-fold values $N$.
    H : array_like
        Hubble parameter values in s^-1 evaluated at the corresponding $N$.
    N_CMB : float
        E-fold value $N_\mathrm{CMB}$ at which the CMB pivot scale crosses
        the horizon.
    H_CMB : float
        Hubble parameter $H_\mathrm{CMB}$ in s^-1 at the CMB pivot scale.

    Returns
    -------
    k_N : jnp.ndarray
        Comoving wavenumber $k$ in s^-1, with the same shape as `N` and `H`.
    """
    # Calculate the wavenumber k for each N and H
    k_N = CMB_scale_k * (H / H_CMB) * jnp.exp(N - N_CMB)

    return k_N


@jit
def efolds_from_wavenumber_si_units(k, H, N_CMB, H_CMB):
    r"""
    Convert comoving wavenumber $k$ and Hubble rate $H$ to inflationary
    e-folds $N$.

    Inverts the horizon-crossing relation used in
    `wavenumber_from_efolds_si_units`:
    $N = N_\mathrm{CMB} +
    \ln\!\left[k\,/\,(k_\mathrm{CMB}\,H/H_\mathrm{CMB})\right]$.

    Parameters
    ----------
    k : array_like
        Comoving wavenumber values $k$ in s^-1.
    H : array_like
        Hubble parameter values in s^-1 evaluated at the corresponding $k$.
    N_CMB : float
        E-fold value $N_\mathrm{CMB}$ at which the CMB pivot scale crosses
        the horizon.
    H_CMB : float
        Hubble parameter $H_\mathrm{CMB}$ in s^-1 at the CMB pivot scale.

    Returns
    -------
    N : jnp.ndarray
        Number of e-folds $N$, with the same shape as `k` and `H`.
    """
    # Calculate the number of e-folds N for each k
    N = N_CMB + jnp.log(k / (CMB_scale_k * (H / H_CMB)))

    return N


@jit
def H_from_wavenumber(k, N, H, N_CMB, H_CMB):
    r"""
    Interpolate the Hubble rate $H$ as a function of comoving wavenumber $k$.

    First maps the inflationary trajectory $(N, H)$ to a wavenumber array via
    `wavenumber_from_efolds_si_units`, sorts it in ascending order, then
    linearly interpolates $H$ at the requested $k$ values.

    Parameters
    ----------
    k : array_like
        Comoving wavenumber values $k$ in s^-1 at which $H$ is evaluated.
    N : array_like
        Inflationary e-fold array describing the background trajectory.
    H : array_like
        Hubble parameter values in s^-1 corresponding to `N`.
    N_CMB : float
        E-fold value $N_\mathrm{CMB}$ at which the CMB pivot scale crosses
        the horizon.
    H_CMB : float
        Hubble parameter $H_\mathrm{CMB}$ in s^-1 at the CMB pivot scale.

    Returns
    -------
    H_k : jnp.ndarray
        Hubble parameter $H(k)$ in s^-1, with the same shape as `k`.
    """

    # Calculate the wavenumber k as a function of N and H
    k_N = wavenumber_from_efolds_si_units(N, H, N_CMB, H_CMB)

    # Sort the wavenumber k and Hubble parameter H values
    sorted_indices = jnp.argsort(k_N)
    k_N_sorted = k_N[sorted_indices]
    H_N_sorted = H[sorted_indices]

    # In units of the CMB scale: jax < 0.11 treats intervals of xp narrower
    # than about 5e-32 as empty, which k in s^-1 can be.
    H_k = jnp.interp(k / CMB_scale_k, k_N_sorted / CMB_scale_k, H_N_sorted)

    return H_k
