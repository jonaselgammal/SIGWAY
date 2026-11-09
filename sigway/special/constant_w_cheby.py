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
``scripts/generate_w_kernel_cheby.py`` for how the coefficients are built and
validated against the series.

The interpolant is branch-split at y=1 with a ``log|1-y|`` coordinate; the
``|1-y^2|^b`` factor (which lives in the kernel normalisation) keeps ``G``
bounded across the y=1 log-divergence.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

_DATA = os.path.join(os.path.dirname(__file__), "data", "w_kernel_cheby.npz")
_T = np.load(_DATA)
_COEFFS_LT1 = jnp.asarray(_T["coeffs_lt1"])
_COEFFS_GT1 = jnp.asarray(_T["coeffs_gt1"])
B_MIN = float(_T["b_min"])
B_MAX = float(_T["b_max"])
_LA_LO, _LA_HI = float(_T["la_lo"]), float(_T["la_hi"])
_LB_LO, _LB_HI = float(_T["lb_lo"]), float(_T["lb_hi"])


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


def G_cheby(b, y):
    """``G(b, y) = |1-y^2|^b * term(b, y)`` via the Chebyshev interpolant."""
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
    return jnp.exp(logG)
