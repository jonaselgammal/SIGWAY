r"""Quadrature over the $(s, t)$ plane for scalar-induced gravitational waves.

Every integrator reduces the double integral to a weighted sum over nodes,

$$
\overline{I^2}(k) \approx \sum_i w_i\, \overline{I^2}(t_i, s_i, k)\,
    \mathcal{G}(t_i, s_i)\, \mathcal{P}_\zeta(k u_i)\, \mathcal{P}_\zeta(k v_i),
$$

plus, for kernels with a delta-function term, a one-dimensional sum over $s$
at each of the kernel's singular points. The sum is shared; an integrator only
decides where the nodes go and what they weigh, by implementing `nodes`.
Everything is written in jax: node placement, weights and the sum trace under
``jit`` and differentiate in every parameter, including those that move the
singular points or the source cutoff.

* [SimpsonIntegrator][sigway.integrators.SimpsonIntegrator] places the nodes
  itself, splitting $t$ at the kernel's singular points. The default.
* [GaussLegendreIntegrator][sigway.integrators.GaussLegendreIntegrator] does
  the same with Gauss-Legendre nodes and integrates the exact domain of a
  source with a sharp cutoff.
* [GridIntegrator][sigway.integrators.GridIntegrator] uses grids you supply.

See [Theory: the $(s,t)$
reparameterisation](../theory/index.md#in-the-codes-st-variables) for the
integrand.
"""

from sigway.integrators.base import Integrator
from sigway.integrators.grid import GridIntegrator
from sigway.integrators.simpson import (
    SimpsonIntegrator,
    simpson_weights_nonuniform,
    simpson_weights_uniform,
)
from sigway.integrators.gauss_legendre import GaussLegendreIntegrator

__all__ = [
    "Integrator",
    "SimpsonIntegrator",
    "GaussLegendreIntegrator",
    "GridIntegrator",
    "simpson_weights_uniform",
    "simpson_weights_nonuniform",
]
