"""Composite Simpson quadrature on user-supplied grids."""

import jax.numpy as jnp

from sigway.integrators.base import Integrator, _resonance_nodes_on_s_rule
from sigway.integrators.simpson import (
    simpson_weights_nonuniform,
    simpson_weights_uniform,
)


class GridIntegrator(Integrator):
    r"""Composite Simpson quadrature on grids you supply.

    $s$ uses the uniform rule and $t$ the non-uniform rule, so the result is
    the 1.0 ``SimpsonIntegrator(s, t)`` one. The grid is not split at the
    kernel's singular points; if one moves with a parameter, build the $t$
    grid around ``kernel.t_singular(...)`` in a callable. The integral a
    kernel supplies over a core (``kernel.t_core``) is not added, since a
    grid running through the singular point already covers that range.

    Parameters
    ----------
    s : array_like or callable
        Uniform nodes on $[0, 1]$, or ``s(kvec, *theta)`` returning them.
        ``theta`` is ``(*theta_pz, *theta_k)``.
    t : array_like or callable
        Nodes in $t$: a 1-D array shared by every $k$, an array of shape
        ``(nt, nk)`` with one column per $k$, or ``t(kvec, *theta)``
        returning either.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from sigway.integrators import GridIntegrator
    >>> t = jnp.concatenate([jnp.linspace(1e-5, 0.999, 200),
    ...                      jnp.geomspace(1.0, 1e3, 800)])
    >>> integ = GridIntegrator(jnp.linspace(0.0, 1.0, 10), t)
    """

    def __init__(self, s, t):
        self.s = s
        self.t = t

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        s = jnp.asarray(self.s(kvec, *theta) if callable(self.s) else self.s)
        t = jnp.asarray(self.t(kvec, *theta) if callable(self.t) else self.t)
        if t.ndim == 1:
            t = jnp.broadcast_to(t[:, None], (t.shape[0], kvec.shape[0]))
        w_s = simpson_weights_uniform(s)
        w_t = simpson_weights_nonuniform(t)
        bulk = (
            s[:, None, None],
            t[None],
            w_s[:, None, None] * w_t[None],
            kvec[None, None, :],
        )
        if len(kernel.t_core(*theta_k)):
            return bulk, None
        return bulk, _resonance_nodes_on_s_rule(kernel, s, w_s, kvec, theta_k)
