"""Special-function machinery for the SIGW kernels.

Two flavours live here:

* :mod:`sigway.special.legendre_series` -- the associated Legendre functions
  (Ferrer P, Q and Olver QL) and a gamma helper, evaluated exactly through the
  Gauss hypergeometric series. Reference/oracle implementation; exact per point
  but slow on a full grid.
* :mod:`sigway.special.constant_w_cheby` -- a fast, differentiable Chebyshev
  approximation of the specific Legendre combination ``G(b, y)`` that backs the
  constant equation-of-state kernel (``sigway.kernels.ConstantWKernel``), and
  the closed-form integral of ``G`` across the resonance, where it diverges.

This is the place to add further special functions or approximations (e.g. a
``*_table`` backend, or another function family) without cluttering the package
root. Public helpers are re-exported here so callers can import them from
``sigway.special`` regardless of which module they physically live in.
"""

from sigway.special.legendre_series import (
    gamma_jax,
    hyp2f1_jax,
    hyp2f1_norm,
    P_jax,
    Q_jax,
    QL_jax,
    PplusP_jax,
    QplusQ_jax,
    QLplusQL_jax,
)
from sigway.special.constant_w_cheby import FLOOR, G_cheby, G_core_mean

__all__ = [
    "gamma_jax",
    "hyp2f1_jax",
    "hyp2f1_norm",
    "P_jax",
    "Q_jax",
    "QL_jax",
    "PplusP_jax",
    "QplusQ_jax",
    "QLplusQL_jax",
    "G_cheby",
    "G_core_mean",
    "FLOOR",
]
