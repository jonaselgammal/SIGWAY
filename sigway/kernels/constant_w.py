r"""Constant equation-of-state kernel.

Provides [ConstantWKernel][sigway.kernels.ConstantWKernel] for GWs induced
during an era with constant $w = p/\rho$ and adiabatic sound speed
$c_s = \sqrt{w}$, and its closed-form core [I_sq_w][sigway.kernels.I_sq_w].
"""

import jax
import jax.numpy as jnp
from jax import jit

from sigway.kernels.base import Kernel, get_u, get_v
from sigway.special import gamma_jax, G_cheby, G_core_mean, FLOOR

jax.config.update("jax_enable_x64", True)


# Constant equation-of-state (w) kernel. For a constant-w background the
# oscillation-averaged transfer function is expressed through associated
# Legendre functions of index b = (1 - 3w)/(1 + 3w) and sound speed
# c_s = sqrt(w); see arXiv:1912.05583. The hard special-function part,
# G(b, y) = |1 - y^2|^b * (PplusP + 4/pi^2 (QplusQ + QLplusQL)), is evaluated
# with a precomputed Chebyshev interpolant (sigway.special) -- fast, jit-able
# and smoothly differentiable, unlike the underlying series (too slow on a grid)
# or a lookup table (noisy gradients). At w = 1/3 (b = 0) it reduces to I_sq_RD.
def _const_b(b):
    """b-dependent constant of the kernel normalisation."""
    return (
        (1.0 + b) ** (-2.0 * (1.0 + b))
        * 4.0 ** (2.0 * b)
        * gamma_jax(b + 1.5) ** 4
        * ((b + 2.0) / (2.0 * b + 3.0)) ** 2
    )


def _resonance_distance(t, s, w):
    r"""$d = |1 - |y||$, written so it does not cancel near the resonance."""
    u = get_u(t, s)
    v = get_v(t, s)
    x = jnp.sqrt(w) * (u + v)
    return jnp.abs((1.0 - x) * (1.0 + x)) / (2.0 * w * u * v)


@jit
def I_sq_w(t, s, k, w):
    r"""$\overline{I^2_w}(t, s)$ for a constant equation of state $w$.

    Independent of $k$; the $(k/k_{\rm ref})^{-2b}$ factor is applied in
    `ConstantWKernel.norm`. Within `sigway.special.FLOOR` of the resonance
    the value is held constant; `ConstantWKernel` integrates that region
    analytically.

    Parameters
    ----------
    t, s : jax.Array
        Integration variables.
    k : jax.Array
        Unused; kept for the common kernel signature.
    w : float
        Equation of state, in $(0, 1)$; $w = 1/3$ is radiation.

    Returns
    -------
    jax.Array
        $\overline{I^2_w}$, broadcast over $t$ and $s$.
    """
    b = (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
    c_s_sq = w
    u = get_u(t, s)
    v = get_v(t, s)
    one_minus_y = (1.0 - c_s_sq * (u - v) ** 2) / (2.0 * c_s_sq * u * v)
    y = 1.0 - one_minus_y

    # overline I^2 = 4 * norm * term = 2 const_b G / (c_s^4 u^2 v^2),
    # with c_s^4 = w^2 and G = |1-y^2|^b * term (Chebyshev interpolant).
    G = G_cheby(b, y, one_minus_y)
    return 2.0 * _const_b(b) / (w**2 * u**2 * v**2) * G


class ConstantWKernel(Kernel):
    r"""Kernel for scalar-induced GWs produced during a constant-$w$ era.

    The transfer function is built from associated Legendre functions of index
    $b = (1-3w)/(1+3w)$, evaluated through a precomputed Chebyshev interpolant
    (`sigway.special`): fast, jit-able and smoothly differentiable in $w$. At
    $w = 1/3$ ($b = 0$, sound speed $c_s^2 = 1/3$) it reduces to
    `RadiationKernel`.

    At the resonance $t_{\rm res} = 1/\sqrt{w} - 1$ the kernel diverges like
    $|t - t_{\rm res}|^{2b}$ for $w > 1/3$, too steeply for a grid as
    $w \to 1$. The kernel therefore declares a core
    $|t - t_{\rm res}| <$ `t_core` and gives its integral over the core in
    closed form in `overline_Isq_resonance`. `SimpsonIntegrator` and
    `GaussLegendreIntegrator` use it; a `GridIntegrator` grid that runs
    through the resonance samples the clamped table instead and is only
    accurate for $w \lesssim 1/3$.

    $\overline{I^2}$ is independent of $k$, but $\Omega_{\rm GW}$ is not: it
    carries a factor $(k/k_{\rm ref})^{-2b}$, which is applied in `norm`. With
    the default 'RD' preset the prefactor is
    $c_g \Omega_{r,0} h^2 / 6 \times (k/k_{\rm ref})^{-2b}$.

    The `norm` argument sets the units prefactor, as for any other kernel, and
    the $k$-dependent factor multiplies whatever it returns. Override the
    `norm` method instead to replace both.

    Parameters
    ----------
    k_ref : float
        Scale the amplitude is referred to (Mpc$^{-1}$). Pass the physical
        $k_{\rm rh}$ for a physical $\mathcal{P}_\zeta$ amplitude, or a chosen
        pivot, in which case the fitted amplitude absorbs
        $(k_{\rm rh}/k_{\rm ref})^{b}$.
    norm : str, float or callable, optional
        Units prefactor, as in `Kernel`. Defaults to the 'RD' preset.
    """

    k_dependent = False
    param_names = ("w",)
    _default_norm = "RD"

    def __init__(self, k_ref, norm=None):
        super().__init__(norm=norm)
        self.k_ref = float(k_ref)

    def overline_Isq(self, t, s, k, w):
        return I_sq_w(t, s, k, w)

    def t_singular(self, w):
        return (1.0 / jnp.sqrt(w) - 1.0,)

    def t_core(self, w):
        # d = 4 sqrt(w) |t - t_res| / (1 - w s^2) to first order, so outside
        # this width d >= FLOOR at every s and the table is never clamped
        return (1.001 * FLOOR / (4.0 * jnp.sqrt(w)),)

    def overline_Isq_resonance(self, t, s, k, w):
        r"""Integral of $\overline{I^2_w}$ over the core, at $t = t_{\rm res}$.

        The core half-width times the mean of the Legendre term on each side
        (`sigway.special.G_core_mean`), with the smooth factors taken at the
        resonance.
        """
        b = (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
        half = self.t_core(w)[0]
        u = get_u(t, s)
        v = get_v(t, s)
        mean = G_core_mean(
            b, _resonance_distance(t + half, s, w), True
        ) + G_core_mean(b, _resonance_distance(t - half, s, w), False)
        return 2.0 * _const_b(b) / (w**2 * u**2 * v**2) * half * mean

    def norm(self, k, w):
        b = (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
        return super().norm(k, w) * (k / self.k_ref) ** (-2.0 * b)
