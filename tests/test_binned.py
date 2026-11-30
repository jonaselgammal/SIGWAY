"""Binned model: the OmegaGW inference interface.

BinnedOmegaGW returns Omega_GW from precomputed coefficients (no kernel, no
(s, t) integral). A single filled bin is compared with OmegaGW for the same
top-hat P_zeta; the jacobian is checked against central differences in
theta = log10 A.
"""

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from sigway.binned import BinnedOmegaGW  # noqa: E402
from sigway.integrators import GaussLegendreIntegrator  # noqa: E402
from sigway.kernels import RadiationKernel  # noqa: E402
from sigway.perturbations import AnalyticPerturbations  # noqa: E402
from sigway.spectrum import OmegaGW  # noqa: E402


def test_binned_single_bin_matches_integrator():
    model = BinnedOmegaGW(nbins=10)
    lo, hi = float(model.edges[5]), float(model.edges[6])
    theta = np.full(model.nbins, -40.0)
    theta[5] = 0.0
    f = np.asarray(model.k_table[5:7]) / (2 * np.pi)

    top_hat = AnalyticPerturbations(
        lambda k: jnp.where((k >= lo) & (k < hi), 1.0, 0.0)
    )
    integrator = GaussLegendreIntegrator(
        k_max=hi, n_s=40, n_near=200, n_far=200
    )
    exact = np.asarray(OmegaGW(top_hat, RadiationKernel(), integrator)(f))
    np.testing.assert_allclose(np.asarray(model(f, *theta)), exact, rtol=1e-3)


def test_binned_inference_interface():
    model = BinnedOmegaGW(nbins=10)
    n = model.nbins
    assert model.parameter_names == tuple(f"A_{i}" for i in range(n))

    f = np.geomspace(2e-5, 1.0, 50)
    theta = np.full(n, -3.0)
    theta[4], theta[5] = -2.0, -2.5

    jac = np.array(model.jacobian(f, theta))
    assert jac.shape == (len(f), n)
    h = 1e-6
    fd = np.stack(
        [
            (
                np.array(model(f, *(theta + h * e)))
                - np.array(model(f, *(theta - h * e)))
            )
            / (2 * h)
            for e in np.eye(n)
        ],
        axis=-1,
    )
    scale = np.abs(fd).max()
    assert np.max(np.abs(jac - fd)) < 1e-6 * scale
