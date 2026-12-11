"""Composite Simpson weights and the automatic-grid SimpsonIntegrator."""

import numpy as np
import jax.numpy as jnp

from sigway.integrators.base import (
    Integrator,
    _core_widths,
    _resonance_nodes_on_s_rule,
    _singular_points,
)


def simpson_weights_uniform(x):
    """Composite Simpson weights on a uniform grid.

    An odd number of intervals gets a closing correction on the last three
    nodes, as in ``scipy.integrate.simpson``.
    """
    n = x.shape[0]
    h = x[1] - x[0]
    if n % 2 == 1:
        c = np.ones(n)
        c[1:-1:2] = 4.0
        c[2:-1:2] = 2.0
        return h / 3.0 * jnp.asarray(c)
    c = np.zeros(n)
    c[: n - 1] = 1.0
    c[1 : n - 2 : 2] = 4.0
    c[2 : n - 2 : 2] = 2.0
    c = c / 3.0
    c[-1] += 5.0 / 12.0
    c[-2] += 2.0 / 3.0
    c[-3] -= 1.0 / 12.0
    return h * jnp.asarray(c)


def simpson_weights_nonuniform(x):
    """Composite Simpson weights on a non-uniform grid along axis 0.

    The rule of ``scipy.integrate.simpson``, including its closing step for
    an odd number of intervals. ``x`` may carry trailing axes (one grid
    per column).
    """
    n = x.shape[0]
    h = jnp.diff(x, axis=0)
    h0 = h[:-1:2]
    h1 = h[1::2]
    c = (h0 + h1) / 6.0
    i = jnp.arange(0, 2 * h0.shape[0], 2)
    w = jnp.zeros(x.shape, dtype=x.dtype)
    w = w.at[i].add(c * (2.0 - h1 / h0))
    w = w.at[i + 1].add(c * (h0 + h1) ** 2 / (h0 * h1))
    w = w.at[i + 2].add(c * (2.0 - h0 / h1))
    if (n - 1) % 2 == 1:
        a, b = h[-2], h[-1]
        w = w.at[-1].add((2.0 * b**2 + 3.0 * a * b) / (6.0 * (a + b)))
        w = w.at[-2].add((b**2 + 3.0 * b * a) / (6.0 * a))
        w = w.at[-3].add(-(b**3) / (6.0 * a * (a + b)))
    return w


def _simpson_linear(a, b, q, wq):
    return a + (b - a) * q, (b - a) * wq


def _simpson_geometric(a, b, q, wq):
    r = jnp.log(b / a)
    t = a * jnp.exp(r * q)
    return t, t * r * wq


def _simpson_clustered(endpoint, outer, q, wq, q_pos):
    r"""$t = e + (o - e) q^4$: nodes dense at the endpoint $e$.

    The Jacobian vanishes at $q = 0$, so an integrable singularity at the
    endpoint is integrated without loss of order. The node there carries
    zero weight and sits at ``q_pos`` instead, where the kernel is finite.
    """
    t = endpoint + (outer - endpoint) * q_pos**4
    return t, jnp.abs(outer - endpoint) * 4.0 * q**3 * wq


class SimpsonIntegrator(Integrator):
    r"""Composite Simpson quadrature on an automatic grid.

    The $t$ axis is split at the kernel's singular points
    ``kernel.t_singular(*theta_k)``. On each side of a point $\tau$ the nodes
    are clustered toward it by $t = \tau \pm \ell q^4$ with $q$ uniform, so a
    step, a $\log^2$ or an integrable $|t-\tau|^b$ ($b > -3/4$) singularity is
    integrated without loss of order, and the nodes move smoothly when $\tau$
    moves with a parameter (constant $w$). If the kernel declares a core
    around $\tau$ (``kernel.t_core``), the two segments end at its edges and
    the kernel supplies the integral over it. Below the first point the segment
    reaches down to ``t_min``; above the last it extends to $2\tau$, and a
    geometric segment carries the tail to ``t_max``. A kernel without singular
    points gets a linear segment on $[t_{\min}, 1]$ and a geometric one on
    $[1, t_{\max}]$. $s$ uses ``n_s`` uniform nodes on $[0, 1]$.

    Parameters
    ----------
    n_s : int
        Nodes in $s$.
    n_near : int
        Nodes in each clustered segment.
    n_far : int
        Nodes in the geometric tail.
    t_max : float or callable
        Upper limit in $t$, or ``t_max(kvec, *theta)`` returning one value per
        $k$. The integrand at output $k$ needs $t$ up to about
        $2 k_\mathrm{src}/k$ for a source at $k_\mathrm{src}$.
    t_min : float
        Lower limit in $t$; keeps the collinear corner $t = 0$, $s = 1$ off
        the grid.
    """

    def __init__(self, n_s=15, n_near=101, n_far=301, t_max=1e3, t_min=1e-5):
        if min(n_s, n_near, n_far) < 3:
            raise ValueError("Simpson needs at least 3 nodes per segment.")
        self.n_s = int(n_s)
        self.n_near = int(n_near)
        self.n_far = int(n_far)
        self.t_max = t_max
        self.t_min = float(t_min)

    def _t_nodes(self, tau, core, t_max):
        qn = jnp.linspace(0.0, 1.0, self.n_near)[:, None]
        wn = simpson_weights_uniform(qn[:, 0])[:, None]
        qn_pos = qn.at[0].set(0.5 * qn[1])
        qf = jnp.linspace(0.0, 1.0, self.n_far)[:, None]
        wf = simpson_weights_uniform(qf[:, 0])[:, None]
        lo = jnp.full_like(t_max, self.t_min)

        def clip(x):
            return jnp.clip(x, lo, t_max)

        if tau.size == 0:
            one = clip(jnp.ones_like(t_max))
            parts = [
                _simpson_linear(lo, one, qn, wn),
                _simpson_geometric(one, t_max, qf, wf),
            ]
        else:
            parts, lower = [], lo
            for i in range(tau.shape[0]):
                below = clip((tau[i] - core[i]) * jnp.ones_like(t_max))
                above = clip((tau[i] + core[i]) * jnp.ones_like(t_max))
                upper = 2.0 * tau[i]
                if i + 1 < tau.shape[0]:
                    upper = jnp.minimum(upper, 0.5 * (tau[i] + tau[i + 1]))
                upper = clip(upper * jnp.ones_like(t_max))
                parts.append(_simpson_clustered(below, lower, qn, wn, qn_pos))
                parts.append(_simpson_clustered(above, upper, qn, wn, qn_pos))
                lower = upper
            parts.append(_simpson_geometric(lower, t_max, qf, wf))
        t = jnp.concatenate([p[0] for p in parts], axis=0)
        w = jnp.concatenate([p[1] for p in parts], axis=0)
        return t, w

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        t_max = self.t_max(kvec, *theta) if callable(self.t_max) else self.t_max
        t_max = jnp.broadcast_to(jnp.asarray(t_max, dtype=float), kvec.shape)
        t, w_t = self._t_nodes(
            _singular_points(kernel, theta_k),
            _core_widths(kernel, theta_k),
            t_max,
        )
        s = jnp.linspace(0.0, 1.0, self.n_s)
        w_s = simpson_weights_uniform(s)
        bulk = (
            s[:, None, None],
            t[None],
            w_s[:, None, None] * w_t[None],
            kvec[None, None, :],
        )
        return bulk, _resonance_nodes_on_s_rule(kernel, s, w_s, kvec, theta_k)
