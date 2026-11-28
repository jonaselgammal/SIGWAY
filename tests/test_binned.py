"""Binned model: the OmegaGW inference interface.

BinnedOmegaGW returns Omega_GW from precomputed coefficients (no kernel, no
(s, t) integral). It exposes parameter_names, __call__(f, *theta) and
jacobian like OmegaGW; the jacobian is checked against central differences
in theta = log10 A.
"""

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

from sigway.binned import BinnedOmegaGW  # noqa: E402


def test_binned_inference_interface():
    model = BinnedOmegaGW(nbins=10)
    n = model.nbins
    assert model.parameter_names == tuple(f"A_{i}" for i in range(n))

    f = np.geomspace(2e-5, 1.0, 50)
    theta = np.full(n, -3.0)
    theta[4], theta[5] = -2.0, -2.5
    omega = np.array(model(f, *theta))
    assert omega.shape == f.shape and np.all(omega >= 0.0)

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
