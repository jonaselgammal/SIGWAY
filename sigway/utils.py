"""
Numerical and unit-conversion helpers used across SIGWAY.

Provides conversions between the comoving wavenumber $k$, the number of
inflationary e-folds $N$, and the Hubble rate $H$, and spectrum
interpolation.
"""

__all__ = [
    "wavenumber_from_efolds_si_units",
    "efolds_from_wavenumber_si_units",
    "H_from_wavenumber",
    "interpolate_spectrum",
]

# Global
import jax
from jax import jit
from jax import numpy as jnp

# Local
from sigway.constants import CMB_scale_k

# enable 64-bit precision for JAX computations
jax.config.update("jax_enable_x64", True)


# Utils to convert between e-folds, wavenumber, and Hubble parameter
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

    # Interpolation using JAX's interp
    H_k = jnp.interp(k, k_N_sorted, H_N_sorted)

    return H_k


def interpolate_spectrum(x_out, x_in, y_in, mode="linear"):
    r"""Resample a spectrum ``y_in`` from ``x_in`` onto ``x_out``.

    Used by [OmegaGW][sigway.spectrum.OmegaGW] to evaluate the expensive
    integrand on a coarse internal grid and interpolate it onto the requested
    frequencies (the ``interp_grid`` feature).

    Parameters
    ----------
    x_out : jax.Array
        Query points to interpolate onto (e.g. the call-time wavenumbers).
    x_in : jax.Array
        Monotonically increasing sample points ``y_in`` is defined at.
    y_in : jax.Array
        Spectrum values sampled at ``x_in``.
    mode : {"linear", "loglog"}, optional
        ``"linear"`` (default) interpolates ``y_in`` linearly in ``x``.
        ``"loglog"`` interpolates ``log(y_in)`` linearly in ``log(x)``, which
        is exact for a power law.  Non-positive ``y_in`` entries (a sharp
        cutoff, an underflowed tail, or round-off noise) are floored to the
        smallest positive float before the log, so ``"loglog"`` never returns
        ``nan`` / ``-inf``; it stays traceable (no value branching) for use
        under ``jax`` transformations such as ``jacfwd``.

    Returns
    -------
    jax.Array
        The interpolated spectrum evaluated at ``x_out``, same shape as
        ``x_out``.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"linear"`` or ``"loglog"``.
    """
    if mode == "loglog":
        floor = jnp.finfo(y_in.dtype).tiny
        log_y = jnp.log(jnp.maximum(y_in, floor))
        return jnp.exp(jnp.interp(jnp.log(x_out), jnp.log(x_in), log_y))
    if mode == "linear":
        return jnp.interp(x_out, x_in, y_in)
    raise ValueError(
        "mode must be 'linear' or 'loglog', got {!r}.".format(mode)
    )
