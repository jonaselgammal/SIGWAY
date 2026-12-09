"""Fast, differentiable evaluation of the constant-w Legendre terms.

The constant equation-of-state kernel needs

    G(b, y) = |1 - y^2|^b * term(b, y)

where ``term`` is the associated-Legendre combination
``PplusP + 4/pi^2 (QplusQ + QLplusQL)`` of index ``b = (1-3w)/(1+3w)``.
Evaluating the underlying hypergeometric series on a full integration grid is
prohibitively slow (the lockstep ``while_loop`` is dragged to ``max_iter`` by
the near-y=1 points). Here we evaluate a precomputed 2D Chebyshev interpolant of
``log G`` instead -- a Clenshaw recurrence that is O(order) per point, jit-able,
and smoothly differentiable (unlike a lookup table). See
``_generate_constant_w_cheby.py`` for how the coefficients are built and
validated against the series.

The interpolant is branch-split at y=1 with a ``log|1-y|`` coordinate and
covers ``d = |1-|y|| >= FLOOR``. For ``|y| < Y_SPLIT`` it is of ``G`` itself
in ``(b, y^2)``, because ``G`` has a zero at ``b = 0, y = 0``. Closer to a
branch point ``G`` follows a closed-form expansion (``_local_coeffs``), which grows like ``d^(2b)`` for
w > 1/3. Towards y = +1 (large t, the infrared tail of the spectrum)
``G_cheby`` continues with that expansion. Towards y = -1 (the resonance) the
divergence cannot be sampled: ``G_cheby`` holds the value at the floor and
``G_core_mean`` gives the integral across it.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

_DATA = os.path.join(os.path.dirname(__file__), "data", "w_kernel_cheby.npz")
_T = np.load(_DATA)
_COEFFS_IN = jnp.asarray(_T["coeffs_in"])
_COEFFS_LT1 = jnp.asarray(_T["coeffs_lt1"])
_COEFFS_GT1 = jnp.asarray(_T["coeffs_gt1"])
B_MIN = float(_T["b_min"])
B_MAX = float(_T["b_max"])
_LA_LO, _LA_HI = float(_T["la_lo"]), float(_T["la_hi"])
_LB_LO, _LB_HI = float(_T["lb_lo"]), float(_T["lb_hi"])
#: below this |y| the table is of G in (b, y^2), not of log G
Y_SPLIT = float(_T["y_split"])
#: smallest distance d = |1-|y|| from the resonance that the table covers
FLOOR = float(_T["delta"])


def _clenshaw_last(c, x):
    """Chebyshev series, per-point coeffs ``c`` (shape (..., K)) at ``x``."""
    K = c.shape[-1]
    b1 = jnp.zeros_like(x)
    b2 = jnp.zeros_like(x)
    for k in range(K - 1, 0, -1):
        b1, b2 = c[..., k] + 2.0 * x * b1 - b2, b1
    return c[..., 0] + x * b1 - b2


def _cheb2d(C, xb, xy):
    """Evaluate the tensor-product Chebyshev series ``C`` (nb, ny).

    ``xb`` is the b-coordinate and ``xy`` the y-coordinate array, both in
    [-1, 1]. When ``xb`` is a scalar, as it is for a kernel at fixed w, the
    series is contracted over b first, leaving ny coefficients and a single
    recurrence per point. That is the same double sum as running the y
    recurrence for every b-row at every point, at about 1/25 of the cost.
    An array ``xb`` takes the general path below.
    """
    if jnp.ndim(xb) == 0:
        T = [jnp.ones_like(xb), xb]
        for _ in range(2, C.shape[0]):
            T.append(2.0 * xb * T[-1] - T[-2])
        cy = jnp.tensordot(jnp.stack(T), C, axes=(0, 0))  # (ny,)
        b1 = jnp.zeros_like(xy)
        b2 = jnp.zeros_like(xy)
        for k in range(cy.shape[0] - 1, 0, -1):
            b1, b2 = cy[k] + 2.0 * xy * b1 - b2, b1
        return cy[0] + xy * b1 - b2

    ny = C.shape[1]
    xe = xy[..., None]  # broadcast over the nb b-rows
    b1 = jnp.zeros(xe.shape[:-1] + (C.shape[0],))
    b2 = jnp.zeros_like(b1)
    for k in range(ny - 1, 0, -1):
        b1, b2 = C[:, k] + 2.0 * xe * b1 - b2, b1
    gp = C[:, 0] + xe * b1 - b2  # (..., nb)
    return _clenshaw_last(gp, xb)


def G_cheby(b, y, one_minus_y=None):
    """``G(b, y) = |1-y^2|^b * term(b, y)`` via the Chebyshev interpolant.

    For ``0 < 1 - y < FLOOR`` the expansion at ``y = 1`` takes over, matched
    to the table at the floor. Pass ``one_minus_y`` if it is known without
    cancellation. For ``|1 + y| < FLOOR`` the value at the floor is returned.
    """
    xb = 2.0 * (b - B_MIN) / (B_MAX - B_MIN) - 1.0
    ay = jnp.abs(y)
    lt = ay < 1.0
    # safe positive distances so log is finite in both branches everywhere
    d_lt = jnp.where(lt, 1.0 - ay, 0.5)
    d_gt = jnp.where(lt, 0.5, ay - 1.0)
    xA = jnp.clip(
        2.0 * (jnp.log(d_lt) - _LA_LO) / (_LA_HI - _LA_LO) - 1.0, -1.0, 1.0
    )
    xB = jnp.clip(
        2.0 * (jnp.log(d_gt) - _LB_LO) / (_LB_HI - _LB_LO) - 1.0, -1.0, 1.0
    )
    logG = jnp.where(
        lt, _cheb2d(_COEFFS_LT1, xb, xA), _cheb2d(_COEFFS_GT1, xb, xB)
    )
    x_in = jnp.clip(2.0 * (ay / Y_SPLIT) ** 2 - 1.0, -1.0, 1.0)
    G_in = jnp.maximum(_cheb2d(_COEFFS_IN, xb, x_in), 0.0)
    G = jnp.where(ay < Y_SPLIT, G_in, jnp.exp(logG))

    d = 1.0 - y if one_minus_y is None else one_minus_y
    tail = (y > 0.0) & (d < FLOOR)
    d = jnp.where(tail, jnp.maximum(d, 1e-300), FLOOR)
    # first-order correction to the expansion, fixed by continuity at the floor
    at_floor = jnp.exp(_cheb2d(_COEFFS_LT1, xb, -jnp.ones_like(xb)))
    kappa = (at_floor / _G_local(b, FLOOR, True) - 1.0) / FLOOR
    return jnp.where(tail, _G_local(b, d, True) * (1.0 + kappa * d), G)


# Value and slope at b = 0 of A0 in `_local_coeffs`, where it is 0/0. The
# value is 3 ln 2 - 6; the slope is from mpmath.
_A0_AT_0 = 3.0 * np.log(2.0) - 6.0
_A0_SLOPE_AT_0 = 0.7360370985481549


def _local_coeffs(b):
    r"""Coefficients of the expansion of ``G`` at the resonance.

    With $d = |1-|y||$, up to relative $O(d)$,

    $$\pi^2 G = (p + q\,d^b)^2 \quad (|y|>1), \qquad
      \pi^2 G = p^2 + 2pq\cos(\pi b)\,d^b + q^2 d^{2b} \quad (|y|<1),$$

    $q = \Gamma(-b)(2b+3)/(b+1)$,
    $p = 2^b\Gamma(b)\,[1/\Gamma(2b+1) + 2(b+2)/((b+1)\Gamma(2b+3))]$.
    $p$ and $q$ have cancelling poles at $b=0$, so the code uses
    $p + q\,d^b = A_0 + A_1 E$ with $E = (d^b-1)/b$, $A_1 = bq$,
    $A_0 = p+q$, and writes the extra $|y|<1$ term as $K d^b$.
    """
    c = jnp.exp(-gammaln(2.0 * b + 1.0)) + 2.0 * (b + 2.0) / (
        b + 1.0
    ) * jnp.exp(-gammaln(2.0 * b + 3.0))
    bp = jnp.exp(gammaln(1.0 + b)) * 2.0**b * c
    A1 = -jnp.exp(gammaln(1.0 - b)) * (2.0 * b + 3.0) / (b + 1.0)
    small = jnp.abs(b) < 1e-5
    A0 = jnp.where(
        small,
        _A0_AT_0 + _A0_SLOPE_AT_0 * b,
        (bp + A1) / jnp.where(small, 1.0, b),
    )
    K = -jnp.pi**2 * jnp.sinc(0.5 * b) ** 2 * bp * A1
    return A0, A1, K


def _powm1_over_b(b, logd):
    """$E = (d^b - 1)/b$, which is $\\ln d$ at $b = 0$."""
    small = jnp.abs(b) < 1e-9
    return jnp.where(
        small,
        logd * (1.0 + 0.5 * b * logd),
        jnp.expm1(b * logd) / jnp.where(small, 1.0, b),
    )


def _G_local(b, d, inner):
    """``G`` from the expansion in `_local_coeffs`, at distance ``d``."""
    A0, A1, K = _local_coeffs(b)
    logd = jnp.log(d)
    G = (A0 + A1 * _powm1_over_b(b, logd)) ** 2
    return (G + jnp.where(inner, K * jnp.exp(b * logd), 0.0)) / jnp.pi**2


def G_core_mean(b, D, inner):
    r"""Mean of ``G`` over the distance $d \in [0, D]$ from the resonance.

    $\frac1D\int_0^D G\,\mathrm{d}d$ of the expansion in `_local_coeffs`,
    in closed form. It carries the factor $1/(1+2b)$ that diverges as
    $w \to 1$. ``inner`` selects the side $|y| < 1$.
    """
    A0, A1, K = _local_coeffs(b)
    logD = jnp.log(D)
    E = _powm1_over_b(b, logD)
    m1 = (E - 1.0) / (1.0 + b)
    m2 = (E**2 - 2.0 * m1) / (1.0 + 2.0 * b)
    mean = A0**2 + 2.0 * A0 * A1 * m1 + A1**2 * m2
    mean = mean + jnp.where(inner, K * jnp.exp(b * logD) / (1.0 + b), 0.0)
    return mean / jnp.pi**2
