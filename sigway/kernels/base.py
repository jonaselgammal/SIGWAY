r"""Shared foundation for the kernel package: geometry, normalisation, ABC.

This module holds the pieces every concrete kernel builds on:

* the $(t, s) \leftrightarrow (u, v)$ coordinate helpers
  ([get_u][sigway.kernels.get_u], [get_v][sigway.kernels.get_v]) and the
  geometric projection factor ([polynomial][sigway.kernels.polynomial]);
* the $\Omega_{\rm GW}$ normalisation presets and the
  [resolve_norm_preset][sigway.kernels.resolve_norm_preset] helper that turns a
  norm specification into a callable;
* the abstract [Kernel][sigway.kernels.Kernel] base class.

The closed-form era kernels live one-per-module alongside their
[Kernel][sigway.kernels.Kernel] subclass (``radiation``, ``matter``,
``instant_emd``); everything is re-exported from ``sigway.kernels``.
"""

import jax
from jax import jit

from sigway.constants import (
    SM_CG_factor,
    Omega_radiation_h2_today,
)

jax.config.update("jax_enable_x64", True)

# Normalisation presets: the Omega_GW prefactor in front of the (s, t)
# integral of polynomial * I^2 * P_zeta * P_zeta. "RD" is today's value
# c_g * Omega_r,0 / 6; "CT"/"bare" is the dimensionless 1/6.
NORM_PRESETS = {
    "RD": SM_CG_factor / 6.0 * Omega_radiation_h2_today,
    "CT": 1.0 / 6.0,
    "bare": 1.0 / 6.0,
}


def resolve_norm_preset(spec):
    r"""Turn a normalisation spec into a uniform ``k -> value`` callable.

    Wraps a preset key (from :data:`NORM_PRESETS`: ``'RD'``, ``'CT'``,
    ``'bare'``) or a constant float as ``lambda k: value``, and returns a
    ``k``-dependent callable unchanged, so every kernel's norm shares one
    ``(k)`` signature. Raises ``ValueError`` on an unknown preset string.
    """
    if isinstance(spec, str):
        if spec not in NORM_PRESETS:
            raise ValueError(
                "Unknown norm preset {!r}; choose from {}.".format(
                    spec, sorted(NORM_PRESETS)
                )
            )
        value = NORM_PRESETS[spec]
        return lambda k: value
    if callable(spec):
        return spec
    return lambda k: spec


@jit
def get_u(t, s):
    r"""Recover the momentum ratio $u = p/k$ from the integration
    variables $(t, s)$.

    Inverts the change of variables in Eq. (4.19) of
    [arXiv:2501.11320](https://arxiv.org/abs/2501.11320):
    $u = (t + s + 1) / 2$, where $t = u + v - 1$ and $s = u - v$.

    Parameters
    ----------
    t : jax.Array
        Dimensionless combination $t = u + v - 1 \geq 0$, integrated over
        $[0, \infty)$.
    s : jax.Array
        Dimensionless combination $s = u - v$, integrated over $[-1, 1]$.

    Returns
    -------
    jax.Array
        The momentum ratio $u = p/k$, with the same shape as the broadcast of
        $t$ and $s$.
    """
    return (t + s + 1.0) / 2.0


@jit
def get_v(t, s):
    r"""Recover the momentum ratio $v = q/k$ from the integration
    variables $(t, s)$.

    Inverts the change of variables in Eq. (4.19) of
    [arXiv:2501.11320](https://arxiv.org/abs/2501.11320):
    $v = (t - s + 1) / 2$, where $t = u + v - 1$ and $s = u - v$.

    Parameters
    ----------
    t : jax.Array
        Dimensionless combination $t = u + v - 1 \geq 0$, integrated over
        $[0, \infty)$.
    s : jax.Array
        Dimensionless combination $s = u - v$, integrated over $[-1, 1]$.

    Returns
    -------
    jax.Array
        The momentum ratio $v = q/k$, with the same shape as the broadcast of
        $t$ and $s$.
    """
    return (t - s + 1.0) / 2.0


@jit
def polynomial(t, s):
    r"""Geometric projection factor $\mathcal{G}$ for tensor-mode sourcing.

    This $k$-independent factor arises from contracting the GW polarisation
    tensor with the stress-energy quadrupole of the two scalar modes,
    $\mathcal{G}(u, v) = [(4v^2 - (1 + v^2 - u^2)^2) / (4uv)]^2$. In terms
    of the integration variables $(t, s)$ it reads

    $$\left[\frac{t(2+t)(s^2-1)}{(1-s+t)(1+s+t)}\right]^2.$$

    It vanishes when $s = \pm 1$ (i.e. $u = 0$ or $v = 0$, collinear
    configuration), and is largest near $u \approx v \approx 1/\sqrt{3}$
    (the resonance).

    Parameters
    ----------
    t : jax.Array
        Dimensionless combination $t = u + v - 1 \geq 0$.
    s : jax.Array
        Dimensionless combination $s = u - v \in [-1, 1]$.

    Returns
    -------
    jax.Array
        Polynomial factor values with the same shape as the broadcast of $t$
        and $s$.
    """

    numerator = t * (2.0 + t) * (s**2 - 1.0)
    denominator = (1.0 - s + t) * (1.0 + s + t)

    return (numerator / denominator) ** 2


class Kernel:
    r"""Abstract base class for scalar-induced GW kernels $\overline{I^2}$.

    A kernel encapsulates $\overline{I^2}(t, s, k, \ldots)$: the
    oscillation-averaged, time-integrated transfer function squared that
    measures how efficiently a pair of scalar curvature perturbations with
    momentum ratios $u = p/k$ and $v = q/k$ sources gravitational waves at
    wave-number $k$ during a particular cosmological expansion era.  The
    energy density spectrum is

    $$\Omega_{\rm GW}(k) = \mathcal{N}(k) \int_0^\infty dt \int_0^1 ds\;
      \mathcal{G}(t, s)\,\overline{I^2}(t, s, k)\; \mathcal{P}_\zeta(k\,u)\,
      \mathcal{P}_\zeta(k\,v),$$

    where $\mathcal{G}$ is the geometric factor
    ([polynomial][sigway.kernels.polynomial]), $\mathcal{N}(k)$ the
    normalisation returned by `norm` and $\mathcal{P}_\zeta$ the
    dimensionless scalar power spectrum.

    Concrete subclasses implement `overline_Isq` and set `param_names`. A
    kernel that is not smooth in $t$ (a step, a logarithm or an integrable
    power-law divergence) says where in `t_singular`, so the integrators can
    split the $t$ integral there. A kernel with a delta-function term in $t$
    also implements `overline_Isq_resonance`, its coefficient at each of
    those points. A kernel whose divergence cannot be sampled declares a core
    around the point in `t_core` and returns its own integral over that core
    from `overline_Isq_resonance`.

    `overline_Isq` integrated over the $(s, t)$ domain plus
    `overline_Isq_resonance` summed over $s$ at each point of `t_singular`
    must cover the $t$ axis exactly once. `t_core` gives the half-width of
    the strip around each singular point that the resonance term accounts
    for, zero for a delta function.

    Parameters
    ----------
    norm : str, float, or callable, optional
        Overall normalisation $\mathcal{N}(k)$ applied to $\Omega_{\rm GW}$.
        A string must be one of the preset keys (``'RD'``, ``'CT'``,
        ``'bare'``); a float is used as a constant; a callable must accept a
        wave-number array $k$ and return the prefactor.  The ``'RD'`` preset
        gives today's astrophysical value $c_g\,\Omega_{r,0}h^2/6$; ``'CT'``
        and ``'bare'`` give the dimensionless $1/6$.  Defaults to the
        subclass ``_default_norm``.

    Attributes
    ----------
    k_dependent : bool
        ``True`` if $\overline{I^2}$ depends explicitly on $k$, requiring a
        separate kernel evaluation for each wave-number.
    param_names : tuple of str
        Names of any additional physical parameters the kernel requires
        beyond $(t, s, k)$, e.g. ``('etaR',)`` for the transition time.
    overline_Isq_resonance : callable or None
        The resonance term: the coefficient of a delta function at each
        point of `t_singular`, or the integral of $\overline{I^2}$ over the core
        `t_core` around it, with the signature of `overline_Isq`; None if
        there is neither.
    nonsmooth_params : tuple of str
        Kernel parameters whose gradient requires finite differences rather
        than JAX auto-differentiation.
    differentiable : bool
        False for a kernel jax cannot differentiate (a host callback);
        `OmegaGW.jacobian` then takes every column by finite differences.
    norm_spec : str, float, or callable
        The normalisation specification as passed at construction.

    Raises
    ------
    ValueError
        If *norm* is a string that is not a recognised preset.
    """

    k_dependent = False
    param_names = ()
    overline_Isq_resonance = None
    # kernel params whose derivative needs finite differences (see
    # ScalarPerturbations.nonsmooth_params); none for the current kernels.
    nonsmooth_params = ()
    differentiable = True
    _default_norm = "RD"

    def __init__(self, norm=None):
        spec = self._default_norm if norm is None else norm
        self._norm = resolve_norm_preset(spec)
        self.norm_spec = spec

    def norm(self, k, *kparams):
        r"""Return the $\Omega_{\rm GW}$ overall prefactor evaluated at $k$.

        For the ``'RD'`` preset this equals $c_g\,\Omega_{r,0}h^2/6$, giving
        $\Omega_{\rm GW} h^2$ directly in today's radiation background.  For
        ``'CT'`` / ``'bare'`` the prefactor is $1/6$, yielding a
        dimensionless result normalised to the radiation density.

        ``kparams`` are the kernel parameters; the presets ignore them, a
        parameter-dependent norm (e.g. ConstantWKernel's EOS factor) uses them.

        Parameters
        ----------
        k : array-like
            GW wave-number array (s$^{-1}$).

        Returns
        -------
        float or jax.Array
            Normalisation value(s) with the same shape as $k$.
        """
        return self._norm(k)

    def overline_Isq(self, t, s, k, *kparams):
        r"""Oscillation-averaged kernel $\overline{I^2}$ (smooth part).

        Integrated over the $(t, s)$ domain outside the cores. The resonance
        term, if there is one, is `overline_Isq_resonance`.

        Parameters
        ----------
        t : jax.Array
            Dimensionless combination $t = u + v - 1 \geq 0$.
        s : jax.Array
            Dimensionless combination $s = u - v \in [-1, 1]$.
        k : jax.Array
            GW wave-number (s$^{-1}$).
        *kparams :
            Additional physical parameters listed in `param_names`
            (e.g. $\eta_R$ for
            [InstantEMDKernel][sigway.kernels.InstantEMDKernel]).

        Returns
        -------
        jax.Array
            $\overline{I^2}$ values.

        Raises
        ------
        NotImplementedError
            Must be implemented by subclasses.
        """
        raise NotImplementedError

    def t_singular(self, *kparams):
        r"""Values of $t$ at which $\overline{I^2}$ is not smooth.

        For the sound-horizon resonance of a fluid with sound speed $c_s$
        this is $u + v = 1/c_s$, i.e. $t = 1/c_s - 1$. The location may
        depend on the kernel parameters.

        Parameters
        ----------
        *kparams :
            The parameters listed in `param_names`.

        Returns
        -------
        tuple
            The singular points; empty for a smooth kernel.
        """
        return ()

    def t_core(self, *kparams):
        r"""Half-widths in $t$ of the cores around the points of `t_singular`.

        `SimpsonIntegrator` and `GaussLegendreIntegrator` place no node
        within a core. The kernel integrates $\overline{I^2}$ over it
        analytically and returns the result from `overline_Isq_resonance`.

        Parameters
        ----------
        *kparams :
            The parameters listed in `param_names`.

        Returns
        -------
        tuple
            One half-width per singular point; empty for no cores.
        """
        return ()
