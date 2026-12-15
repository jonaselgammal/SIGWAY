"""Gauss-Legendre quadrature on the exact domain of a sharp source cutoff."""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
import jax.numpy as jnp

from sigway.integrators.base import Integrator, _core_widths, _singular_points


@lru_cache(maxsize=None)
def _gl_rule(m):
    return leggauss(m)


@lru_cache(maxsize=None)
def _gl_table(n_max):
    """Gauss-Legendre rules of every order 2..n_max on [-1, 1].

    Row m holds the m-point rule in its first m entries; the rest repeat the
    first node with zero weight. Rows 0 and 1 are empty. A traced node count
    selects its rule by indexing. Built once per process.
    """
    x = np.zeros((n_max + 1, n_max))
    w = np.zeros((n_max + 1, n_max))
    for m in range(2, n_max + 1):
        xm, wm = _gl_rule(m)
        x[m, :m], w[m, :m] = xm, wm
        x[m, m:] = xm[0]
    x.flags.writeable = False
    w.flags.writeable = False
    return x, w


def _gl_slots(order):
    """Array length of a segment: a split shares ``max(order, 4)`` nodes."""
    return max(order, 4)


def _gl_counts(order, frac, split):
    """Node counts either side of a split, as SIGWKernels's ``split_counts``.

    Without a split all ``order`` nodes go to the left part.
    """
    n = _gl_slots(order)
    left = jnp.clip(jnp.round(frac * n), 2, n - 2).astype(int)
    n_left = jnp.where(split, left, order)
    n_right = jnp.where(split, n - left, 0)
    return n_left, n_right


def _gl_split(table, slots, a, c, b, n_left, n_right):
    """``n_left`` GL nodes on $[a, c]$ and ``n_right`` on $[c, b]$.

    Both rules share one array of ``slots`` entries, left first, so a split
    whose position and node counts vary with $k$ keeps a fixed shape.
    """
    X, W = table
    j = jnp.arange(slots)[:, None]
    left = j < n_left
    jr = jnp.clip(j - n_left, 0, slots - 1)
    xl, wl = X[n_left, j], W[n_left, j]
    xr, wr = X[n_right, jr], W[n_right, jr]
    t = jnp.where(
        left, 0.5 * (c - a) * (xl + 1.0) + a, 0.5 * (b - c) * (xr + 1.0) + c
    )
    w = jnp.where(left, 0.5 * (c - a) * wl, 0.5 * (b - c) * wr)
    return t, w


def _gl_plain(table, order, a, b, kink):
    """``order`` GL nodes on $[a, b]$, split at the kink if it lies inside."""
    split = (a < kink) & (kink < b)
    frac = (kink - a) / jnp.where(b > a, b - a, 1.0)
    n_left, n_right = _gl_counts(order, frac, split)
    c = jnp.where(split, kink, b)
    return _gl_split(table, _gl_slots(order), a, c, b, n_left, n_right)


def _gl_clustered(table, order, endpoint, outer, kink):
    r"""``order`` GL nodes from ``outer`` to ``endpoint``, dense at the latter.

    $t = e \mp \ell q^4$ with $q$ Gauss-Legendre on $[0, 1]$, split in $q$
    at the kink if it lies inside. A segment of zero length has zero weight.
    """
    below = outer < endpoint
    length = jnp.abs(endpoint - outer)
    lo = jnp.minimum(endpoint, outer)
    hi = jnp.maximum(endpoint, outer)
    split = (lo < kink) & (kink < hi)
    safe = jnp.where(length > 0, length, 1.0)
    q_kink = (jnp.abs(kink - endpoint) / safe) ** 0.25
    n_left, n_right = _gl_counts(order, q_kink, split)
    c = jnp.where(split, q_kink, 1.0)
    q, wq = _gl_split(table, _gl_slots(order), 0.0, c, 1.0, n_left, n_right)
    q2 = q * q
    delta = length * q2 * q2
    t = jnp.where(below, endpoint - delta, endpoint + delta)
    return t, wq * 4.0 * length * q2 * q


class GaussLegendreIntegrator(Integrator):
    r"""Gauss-Legendre quadrature, clustered at the kernel's singular points.

    With a source cutoff ``k_max`` it integrates the exact triangular domain
    $s \in [0, \min(1, t_\mathrm{cap} - t)]$, $t \in [0, t_\mathrm{cap}]$,
    $t_\mathrm{cap} = 2k_\mathrm{max}/k - 1$, removing the error of a grid that
    cuts across the support edge; $t$ segments are split at the kink
    $t = t_\mathrm{cap} - 1$ of the $s$ range. Around each singular point
    $\tau$ in ``kernel.t_singular`` the nodes are clustered from both sides by
    $t = \tau \mp \ell q^4$, from the previous point (or 0) below and up to
    $2\tau$ above; ``n_far`` plain nodes cover the rest. A core declared by
    the kernel (``kernel.t_core``) is left out: the clusters end at its edges.
    When $t_\mathrm{cap}$
    lies below the first singular point, $[0, t_\mathrm{cap}]$ gets
    ``2 n_near`` plain nodes. For a single singular point this is the grid of
    SIGWKernels's own ``build_ts_grid``, node for node.

    The split at the kink apportions the nodes of a segment by rounding, so
    their count on each side varies with $k$. Both sides share one fixed-size
    array and the few unused entries carry zero weight, which keeps the grid
    jittable and differentiable in the parameters, ``k_max`` included.

    Parameters
    ----------
    k_max : float, callable or None
        Source cutoff in the units of ``kvec`` ($2\pi f$), or
        ``k_max(kvec, *theta)``. None for a source without a cutoff, in which
        case ``t_max`` closes the domain.
    n_s, n_near, n_far : int
        Gauss-Legendre nodes in $s$, in each clustered $t$ segment and in the
        remaining $t$ range.
    t_max : float or None
        Upper limit in $t$ when ``k_max`` is None.
    """

    def __init__(self, k_max=None, n_s=5, n_near=40, n_far=20, t_max=None):
        if k_max is None and t_max is None:
            raise ValueError("Give k_max (source cutoff) or t_max.")
        if min(n_s, n_near, n_far) < 2:
            raise ValueError("Gauss-Legendre needs at least 2 nodes.")
        self.k_max = k_max
        self.n_s = int(n_s)
        self.n_near = int(n_near)
        self.n_far = int(n_far)
        self.t_max = t_max

    def _t_nodes(self, t_cap, tau, core, kink):
        if tau.size == 0:
            order = 2 * self.n_near + self.n_far
            table = tuple(map(jnp.asarray, _gl_table(_gl_slots(order))))
            return _gl_plain(table, order, 0.0, t_cap, kink)
        orders = (self.n_near, self.n_far, 2 * self.n_near)
        n_max = max(_gl_slots(o) for o in orders)
        table = tuple(map(jnp.asarray, _gl_table(n_max)))
        parts, lower = [], jnp.zeros_like(t_cap)
        for i in range(tau.shape[0]):
            upper = jnp.minimum(2.0 * tau[i], t_cap)
            if i + 1 < tau.shape[0]:
                upper = jnp.minimum(upper, 0.5 * (tau[i] + tau[i + 1]))
            ends = (tau[i] - core[i], lower), (tau[i] + core[i], upper)
            for edge, outer in ends:
                endpoint = jnp.minimum(edge, t_cap)
                parts.append(
                    _gl_clustered(table, self.n_near, endpoint, outer, kink)
                )
            lower = upper
        parts.append(_gl_plain(table, self.n_far, lower, t_cap, kink))
        t = jnp.concatenate([p[0] for p in parts])
        w = jnp.concatenate([p[1] for p in parts])

        # below the first singular point the whole domain is one plain segment
        tp, wp = _gl_plain(table, 2 * self.n_near, 0.0, t_cap, kink)
        pad = t.shape[0] - tp.shape[0]
        tp = jnp.concatenate([tp, jnp.broadcast_to(tp[:1], (pad, tp.shape[1]))])
        wp = jnp.concatenate([wp, jnp.zeros((pad, wp.shape[1]))])
        below_first = t_cap <= tau[0]
        return jnp.where(below_first, tp, t), jnp.where(below_first, wp, w)

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        cutoff = self.k_max is not None
        if cutoff:
            k_max = (
                self.k_max(kvec, *theta) if callable(self.k_max) else self.k_max
            )
            t_cap = 2.0 * k_max / kvec - 1.0
            kink = jnp.where(t_cap > 1.0, t_cap - 1.0, -1.0)
        else:
            t_cap = jnp.full(kvec.shape, float(self.t_max))
            kink = jnp.full(kvec.shape, -1.0)
        # k at or beyond 2 k_max has no support. Its column repeats the nodes
        # and the k of the widest domain with zero weight, so the kernel sees
        # nothing it is not evaluated on anyway.
        empty = t_cap <= 0.0
        widest = jnp.argmax(t_cap)
        t_cap = jnp.where(empty, t_cap[widest], t_cap)
        t_cap = jnp.where(t_cap > 0.0, t_cap, 1.0)
        kink = jnp.where(empty, kink[widest], kink)
        k_node = jnp.where(empty, kvec[widest], kvec)
        tau = _singular_points(kernel, theta_k)
        t, w_t = self._t_nodes(t_cap, tau, _core_widths(kernel, theta_k), kink)
        w_t = jnp.where(empty, 0.0, w_t)

        # unused slots repeat the heaviest node of their k, so the kernel is
        # only ever evaluated where the grid has a real node
        heaviest = jnp.take_along_axis(t, jnp.argmax(w_t, axis=0)[None], 0)
        t = jnp.where(w_t > 0.0, t, heaviest)

        xs, ws = map(jnp.asarray, _gl_rule(self.n_s))
        if cutoff:
            s_up = jnp.clip(jnp.minimum(1.0, t_cap - t), 0.0, 1.0)
        else:
            s_up = jnp.ones_like(t)
        bulk = (
            0.5 * s_up[None] * (1.0 + xs[:, None, None]),
            t[None],
            w_t[None] * 0.5 * s_up[None] * ws[:, None, None],
            k_node[None, None, :],
        )
        if kernel.overline_Isq_resonance is None or tau.size == 0:
            return bulk, None

        inside = (tau[:, None] < t_cap[None]) & ~empty[None]
        if cutoff:
            d_up = jnp.clip(jnp.minimum(1.0, t_cap[None] - tau[:, None]), 0, 1)
        else:
            d_up = jnp.ones((tau.shape[0], kvec.shape[0]))
        d_up = jnp.where(inside, d_up, 0.0)
        res = (
            0.5 * d_up[:, None] * (1.0 + xs[None, :, None]),
            tau[:, None, None],
            0.5 * d_up[:, None] * ws[None, :, None],
            k_node[None, None, :],
        )
        return bulk, res
