r"""Primordial curvature power spectrum $\mathcal{P}_\zeta(k)$.

Every model of $\mathcal{P}_\zeta$ exposes the same interface to the
integrator:

* [ScalarPerturbations][sigway.perturbations.ScalarPerturbations], the base
  class that defines it;
* [AnalyticPerturbations][sigway.perturbations.AnalyticPerturbations], any
  closed-form $\mathcal{P}_\zeta(k, \theta)$;
* [SingleFieldPerturbations][sigway.perturbations.SingleFieldPerturbations],
  the Mukhanov-Sasaki solution for an inflaton potential (in
  ``sigway.perturbations.inflation``).
"""

from sigway.perturbations.base import ScalarPerturbations
from sigway.perturbations.analytic import AnalyticPerturbations
from sigway.perturbations.inflation import (
    ConsistencyError,
    SingleFieldPerturbations,
    SolverOptions,
)

__all__ = [
    "ScalarPerturbations",
    "AnalyticPerturbations",
    "SingleFieldPerturbations",
    "SolverOptions",
    "ConsistencyError",
]
