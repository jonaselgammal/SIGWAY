r"""Constant equation-of-state kernel.

Provides [ConstantWKernel][sigway.kernels.ConstantWKernel] for GWs induced
during an era with constant $w = p/\rho$ and adiabatic sound speed
$c_s = \sqrt{w}$, and its closed-form core [I_sq_w][sigway.kernels.I_sq_w].
"""

import jax
import jax.numpy as jnp
from jax import jit

from sigway.kernels.base import Kernel, get_u, get_v
from sigway.special import gamma_jax, G_cheby

jax.config.update("jax_enable_x64", True)


# Constant equation-of-state (w) kernel. For a constant-w background the
# oscillation-averaged transfer function is expressed through associated
# Legendre functions of index b = (1 - 3w)/(1 + 3w) and sound speed
# c_s = sqrt(w); see arXiv:1912.05583. The hard special-function part,
# G(b, y) = |1 - y^2|^b * (PplusP + 4/pi^2 (QplusQ + QLplusQL)), is evaluated
# with a precomputed Chebyshev interpolant (sigway.special) -- fast, jit-able
# and smoothly differentiable, unlike the underlying series (too slow on a grid)
# or a lookup table (noisy gradients). At w = 1/3 (b = 0) it reduces to I_sq_RD.
@jit
def I_sq_w(t, s, k, w):
    r"""
    :math:`\overline{I^2_w(t, s)}` for a constant equation of state
    :math:`w \in (0, 1)`. This term is independent of :math:`k`; the
    :math:`(k/k_{\rm ref})^{-2b}` factor lives in `ConstantWKernel.norm`.

    Parameters:
    - t: jax.numpy.ndarray
        Array of t values.
    - s: jax.numpy.ndarray
        Array of s values.
    - k: jax.numpy.ndarray
        Array of k values (unused; kept for the common kernel signature).
    - w: float
        Equation-of-state parameter, in (0, 1). w = 1/3 is radiation.

    Returns:
    - jax.numpy.ndarray
        Array of :math:`\overline{I^2_w(t, s)}` values.
    """
    b = (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
    c_s_sq = w
    u = get_u(t, s)
    v = get_v(t, s)
    y = 1.0 - (1.0 - c_s_sq * (u - v) ** 2) / (2.0 * c_s_sq * u * v)

    # b-dependent constant pulled out of the kernel normalisation; the
    # |1-y^2|^b / (2 c_s^4 u^2 v^2) part is folded as G / (2 c_s^4 u^2 v^2).
    const_b = (
        (1.0 + b) ** (-2.0 * (1.0 + b))
        * 4.0 ** (2.0 * b)
        * gamma_jax(b + 1.5) ** 4
        * ((b + 2.0) / (2.0 * b + 3.0)) ** 2
    )
    # overline I^2 = 4 * norm * term = 2 const_b G / (c_s^4 u^2 v^2),
    # with c_s^4 = w^2 and G = |1-y^2|^b * term (Chebyshev interpolant).
    return 2.0 * const_b / (w**2 * u**2 * v**2) * G_cheby(b, y)



class ConstantWKernel(Kernel):
    r"""Kernel for scalar-induced GWs produced during a constant-$w$ era.

    The transfer function is built from associated Legendre functions of index
    $b = (1-3w)/(1+3w)$, evaluated through a precomputed Chebyshev interpolant
    (`sigway.special`): fast, jit-able and smoothly differentiable in $w$. At
    $w = 1/3$ ($b = 0$, sound speed $c_s^2 = 1/3$) it reduces to
    `RadiationKernel`.

    $\overline{I^2}$ is independent of $k$, but $\Omega_{\rm GW}$ is not: it
    carries a factor $(k/k_{\rm ref})^{-2b}$, which is applied in `norm`. With
    the default 'RD' preset the prefactor is
    $c_g \Omega_{r,0} h^2 / 12 \times (k/k_{\rm ref})^{-2b}$.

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

    def norm(self, k, w):
        b = (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
        return super().norm(k, w) * (k / self.k_ref) ** (-2.0 * b)

