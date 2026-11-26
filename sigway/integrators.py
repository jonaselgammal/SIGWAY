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

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

import jax
import jax.numpy as jnp
from jax import jit

from sigway.kernels import get_u, get_v, polynomial

jax.config.update("jax_enable_x64", True)

__all__ = [
    "Integrator",
    "SimpsonIntegrator",
    "GaussLegendreIntegrator",
    "GridIntegrator",
    "simpson_weights_uniform",
    "simpson_weights_nonuniform",
]


# ---------------------------------------------------------------------------
# The weighted sum shared by every integrator
# ---------------------------------------------------------------------------
def _kint(kvec, u, v):
    """Wavenumber grid spanning the range $ku$ to $kv$ needed by the spectrum.

    Used only when the scalar-perturbation spectrum is backed by a numerical
    solver and needs an interpolation grid; analytic spectra ignore it.
    """
    lo = jnp.minimum(u.min(), v.min()) * kvec.min()
    hi = jnp.maximum(u.max(), v.max()) * kvec.max()
    return jnp.geomspace(lo, hi, 100)


def _weighted_sum(kern, pz, nodes, theta_k):
    """Sum of the integrand over every axis but the last (the output k)."""
    s, t, w, k = nodes
    u = get_u(t, s)
    v = get_v(t, s)
    val = w * kern(t, s, k, *theta_k) * polynomial(t, s) * pz(k * u) * pz(k * v)
    # zero-weight nodes contribute nothing, whatever the kernel returns there
    val = jnp.where(w == 0.0, 0.0, val)
    shape = jnp.broadcast_shapes(s.shape, t.shape, w.shape, k.shape)
    return jnp.broadcast_to(val, shape).reshape(-1, shape[-1]).sum(axis=0)


def _integrate_impl(integrator, kernel, pzeta, kvec, theta_pz, theta_k):
    bulk, delta = integrator.nodes(kernel, kvec, theta_pz, theta_k)
    s, t, _, k = bulk
    pz = pzeta.prepare(_kint(k, get_u(t, s), get_v(t, s)), *theta_pz)
    out = _weighted_sum(kernel.overline_Isq, pz, bulk, theta_k)
    if delta is not None:
        out = out + _weighted_sum(kernel.overline_Isq_delta, pz, delta, theta_k)
    return out


_integrate = jit(_integrate_impl, static_argnums=(0, 1, 2))


class Integrator:
    r"""Base class for $(s, t)$ quadrature.

    Subclasses implement `nodes`; `integrate` evaluates the kernel, the
    geometric factor and both $\mathcal{P}_\zeta$ factors on those nodes and
    sums them. The call is compiled once per (integrator, kernel,
    perturbations) triple and array shape, unless the perturbations cannot be
    traced (``pzeta.jittable`` is False, the Mukhanov-Sasaki solver).
    """

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        r"""Quadrature nodes for the output wavenumbers ``kvec``.

        Returns
        -------
        bulk : tuple
            ``(s, t, w, k)``, broadcastable to a common shape whose last axis
            is the output $k$; every other axis is summed.
        delta : tuple or None
            The same for the delta-function term of the kernel at its
            singular points, or None if the kernel has none.
        """
        raise NotImplementedError

    def integrate(self, kernel, pzeta, kvec, theta_pz, theta_k):
        r"""Un-normalised $\overline{I^2}(k)$ on ``kvec``.

        [OmegaGW][sigway.spectrum.OmegaGW] multiplies the result by
        ``kernel.norm``.
        """
        run = (
            _integrate if getattr(pzeta, "jittable", True) else _integrate_impl
        )
        return run(
            self,
            kernel,
            pzeta,
            jnp.asarray(kvec),
            tuple(theta_pz),
            tuple(theta_k),
        )


def _singular_points(kernel, theta_k):
    return jnp.sort(jnp.asarray(kernel.t_singular(*theta_k), dtype=float))


# ---------------------------------------------------------------------------
# Simpson rules
# ---------------------------------------------------------------------------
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


def _delta_nodes_on_s_rule(kernel, s, w_s, kvec, theta_k):
    """Delta-term nodes at every singular point, on a fixed $s$ rule."""
    if kernel.overline_Isq_delta is None:
        return None
    tau = _singular_points(kernel, theta_k)
    if tau.size == 0:
        return None
    return (
        s[None, :, None],
        tau[:, None, None],
        w_s[None, :, None],
        kvec[None, None, :],
    )


# ---------------------------------------------------------------------------
# GridIntegrator
# ---------------------------------------------------------------------------
class GridIntegrator(Integrator):
    r"""Composite Simpson quadrature on grids you supply.

    $s$ uses the uniform rule and $t$ the non-uniform rule, so the result is
    the 1.0 ``SimpsonIntegrator(s, t)`` one. The grid is not split at the
    kernel's singular points; if one moves with a parameter, build the $t$
    grid around ``kernel.t_singular(...)`` in a callable.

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
        return bulk, _delta_nodes_on_s_rule(kernel, s, w_s, kvec, theta_k)


# ---------------------------------------------------------------------------
# SimpsonIntegrator
# ---------------------------------------------------------------------------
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
    moves with a parameter (constant $w$). Below the first point the segment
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

    def _t_nodes(self, tau, t_max):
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
                ti = clip(tau[i] * jnp.ones_like(t_max))
                upper = 2.0 * tau[i]
                if i + 1 < tau.shape[0]:
                    upper = jnp.minimum(upper, 0.5 * (tau[i] + tau[i + 1]))
                upper = clip(upper * jnp.ones_like(t_max))
                parts.append(_simpson_clustered(ti, lower, qn, wn, qn_pos))
                parts.append(_simpson_clustered(ti, upper, qn, wn, qn_pos))
                lower = upper
            parts.append(_simpson_geometric(lower, t_max, qf, wf))
        t = jnp.concatenate([p[0] for p in parts], axis=0)
        w = jnp.concatenate([p[1] for p in parts], axis=0)
        return t, w

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        t_max = self.t_max(kvec, *theta) if callable(self.t_max) else self.t_max
        t_max = jnp.broadcast_to(jnp.asarray(t_max, dtype=float), kvec.shape)
        t, w_t = self._t_nodes(_singular_points(kernel, theta_k), t_max)
        s = jnp.linspace(0.0, 1.0, self.n_s)
        w_s = simpson_weights_uniform(s)
        bulk = (
            s[:, None, None],
            t[None],
            w_s[:, None, None] * w_t[None],
            kvec[None, None, :],
        )
        return bulk, _delta_nodes_on_s_rule(kernel, s, w_s, kvec, theta_k)


# ---------------------------------------------------------------------------
# GaussLegendreIntegrator
# ---------------------------------------------------------------------------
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
    $2\tau$ above; ``n_far`` plain nodes cover the rest. When $t_\mathrm{cap}$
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

    def _t_nodes(self, t_cap, tau, kink):
        if tau.size == 0:
            order = 2 * self.n_near + self.n_far
            table = tuple(map(jnp.asarray, _gl_table(_gl_slots(order))))
            return _gl_plain(table, order, 0.0, t_cap, kink)
        orders = (self.n_near, self.n_far, 2 * self.n_near)
        n_max = max(_gl_slots(o) for o in orders)
        table = tuple(map(jnp.asarray, _gl_table(n_max)))
        parts, lower = [], jnp.zeros_like(t_cap)
        for i in range(tau.shape[0]):
            endpoint = jnp.minimum(tau[i], t_cap)
            upper = jnp.minimum(2.0 * tau[i], t_cap)
            if i + 1 < tau.shape[0]:
                upper = jnp.minimum(upper, 0.5 * (tau[i] + tau[i + 1]))
            for outer in (lower, upper):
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
        t, w_t = self._t_nodes(t_cap, tau, kink)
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
        if kernel.overline_Isq_delta is None or tau.size == 0:
            return bulk, None

        inside = (tau[:, None] < t_cap[None]) & ~empty[None]
        if cutoff:
            d_up = jnp.clip(jnp.minimum(1.0, t_cap[None] - tau[:, None]), 0, 1)
        else:
            d_up = jnp.ones((tau.shape[0], kvec.shape[0]))
        d_up = jnp.where(inside, d_up, 0.0)
        delta = (
            0.5 * d_up[:, None] * (1.0 + xs[None, :, None]),
            tau[:, None, None],
            0.5 * d_up[:, None] * ws[None, :, None],
            k_node[None, None, :],
        )
        return bulk, delta
