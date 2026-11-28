"""The automatic integrators on kernels with singular points.

Three independent expectations:

* the default SimpsonIntegrator is converged (against a 16x finer one);
* it agrees with GaussLegendreIntegrator, a different rule on a different
  node layout, for every kernel that declares singular points, including
  the integrable divergence of the constant-w kernel for w > 1/3 and the
  delta-function term of the instant eMD kernel;
* Omega_GW is smooth in w, so finite differences at two step sizes agree and
  match jax.jacfwd. A t grid that does not follow t_res = 1/sqrt(w) - 1 fails
  this by orders of magnitude.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from sigway.spectrum import OmegaGW  # noqa: E402
from sigway.integrators import (  # noqa: E402
    GaussLegendreIntegrator,
    SimpsonIntegrator,
)
from sigway.integrators.base import _integrate  # noqa: E402
from sigway.kernels import (  # noqa: E402
    ConstantWKernel,
    InstantEMDKernel,
    RadiationKernel,
)
import _sigway_configs as C  # noqa: E402

CFG = C.ANALYTIC_CONFIGS["lognormal_rd"]
F = jnp.geomspace(2e-4, 5e-3, 25)
K_REF = 2.0 * np.pi * 1e-2

KERNELS = {
    "rd": (RadiationKernel(), ()),
    "w=0.2": (ConstantWKernel(K_REF), (0.2,)),
    "w=0.6": (ConstantWKernel(K_REF), (0.6,)),
    "w=0.9": (ConstantWKernel(K_REF), (0.9,)),
    "instant_emd": (InstantEMDKernel(), (2000.0,)),
}


def _omega(kernel, integrator, kparams):
    model = OmegaGW(C.perturbations_for("lognormal_rd"), kernel, integrator)
    return np.asarray(model(F, *CFG["params"], *kparams))


def _bulk_rel(a, ref):
    m = ref > 1e-3 * ref.max()
    return np.max(np.abs(a[m] / ref[m] - 1.0))


@pytest.mark.parametrize("name", list(KERNELS))
def test_simpson_default_is_converged(name):
    kernel, kp = KERNELS[name]
    default = _omega(kernel, SimpsonIntegrator(), kp)
    fine = _omega(kernel, SimpsonIntegrator(41, 801, 1601), kp)
    assert _bulk_rel(default, fine) < 1e-3


@pytest.mark.parametrize("name", list(KERNELS))
def test_simpson_agrees_with_gauss_legendre(name):
    kernel, kp = KERNELS[name]
    simpson = _omega(kernel, SimpsonIntegrator(41, 801, 1601), kp)
    gl = GaussLegendreIntegrator(t_max=1e3, n_s=20, n_near=200, n_far=400)
    assert _bulk_rel(_omega(kernel, gl, kp), simpson) < 1e-3


@pytest.mark.parametrize("w0", [0.2, 0.3, 0.5, 0.8])
def test_omega_smooth_in_w(w0):
    model = OmegaGW(
        C.perturbations_for("lognormal_rd"),
        ConstantWKernel(K_REF),
        SimpsonIntegrator(),
    )

    def omega(w):
        return model(F, *CFG["params"], w)

    def fd(h):
        return (np.asarray(omega(w0 + h)) - np.asarray(omega(w0 - h))) / (2 * h)

    d3, d4 = fd(1e-3), fd(1e-4)
    jac = np.asarray(jax.jacfwd(omega)(w0))
    big = np.abs(d4) > 1e-2 * np.abs(d4).max()
    assert np.max(np.abs(d3[big] / d4[big] - 1.0)) < 2e-3
    assert np.max(np.abs(jac[big] / d4[big] - 1.0)) < 1e-4


def test_moving_singular_point_does_not_recompile():
    model = OmegaGW(
        C.perturbations_for("lognormal_rd"),
        ConstantWKernel(K_REF),
        SimpsonIntegrator(),
    )
    model(F, *CFG["params"], 0.3)
    n = _integrate._cache_size()
    model(F, *CFG["params"], 0.7)
    assert _integrate._cache_size() == n
