"""The Simpson weights behind GridIntegrator and SimpsonIntegrator.

Independent reference: scipy.integrate.simpson, column by column, for odd
and even node counts (the latter takes the closing correction).
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from scipy.integrate import simpson

jax.config.update("jax_enable_x64", True)

from sigway.integrators import (  # noqa: E402
    simpson_weights_nonuniform,
    simpson_weights_uniform,
)


@pytest.mark.parametrize("n", [101, 100])
def test_uniform_weights_match_scipy(n):
    x = np.linspace(0.0, 1.0, n)
    y = np.cos(3.0 * x) * x**2
    got = float(jnp.sum(simpson_weights_uniform(jnp.asarray(x)) * y))
    assert np.isclose(got, simpson(y, x=x), rtol=1e-13)


@pytest.mark.parametrize("n", [121, 120])
def test_nonuniform_weights_match_scipy_per_column(n):
    x = np.stack([np.geomspace(1.0, 20.0 * c, n) for c in (1.0, 2.0, 5.0)], 1)
    y = np.sin(x) / x
    w = np.asarray(simpson_weights_nonuniform(jnp.asarray(x)))
    ref = [simpson(y[:, j], x=x[:, j]) for j in range(x.shape[1])]
    np.testing.assert_allclose((w * y).sum(axis=0), ref, rtol=1e-12)
