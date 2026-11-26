r"""Quadrature over the $(s, t)$ plane for scalar-induced gravitational waves.

Every integrator reduces the double integral to a weighted sum over nodes,

$$
\overline{I^2}(k) \approx \sum_i w_i\, \overline{I^2}(t_i, s_i, k)\,
    J(t_i, s_i)\, \mathcal{P}_\zeta(k u_i)\, \mathcal{P}_\zeta(k v_i),
$$

plus, for kernels with a delta-function term, a one-dimensional sum over $s$
at each of the kernel's singular points. The sum is shared; an integrator only
decides where the nodes go and what they weigh, by implementing `nodes`.

* [SimpsonIntegrator][sigway.integrators.SimpsonIntegrator] places the nodes
  itself, splitting $t$ at the kernel's singular points. The default, and the
  one to use with jit and gradients.
* [GaussLegendreIntegrator][sigway.integrators.GaussLegendreIntegrator] is the
  same idea with Gauss-Legendre nodes, and integrates the exact domain of a
  source with a sharp cutoff. Runs eagerly.
* [GridIntegrator][sigway.integrators.GridIntegrator] uses grids you supply.

See [Theory: the $(s,t)$
reparameterisation](../theory/index.md#in-the-codes-st-variables) for the
integrand.
"""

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


def _kint(kvec, u, v):
    """Wavenumber grid spanning the range $ku$ to $kv$ needed by the spectrum.

    Used only when the scalar-perturbation spectrum is backed by a numerical
    solver and needs an interpolation grid; analytic spectra ignore it.
    """
    lo = jnp.minimum(u.min(), v.min()) * kvec.min()
    hi = jnp.maximum(u.max(), v.max()) * kvec.max()
    return jnp.geomspace(lo, hi, 100)


def _reduce(val, seg, n_k):
    if seg is None:
        return val.reshape(-1, n_k).sum(axis=0)
    return jax.ops.segment_sum(val, seg, num_segments=n_k)


def _quadrature_impl(
    pzeta, kern, kern_delta, bulk, delta, n_k, theta_pz, theta_k
):
    s, t, w, k, seg = bulk
    shape = jnp.broadcast_shapes(s.shape, t.shape, w.shape, k.shape)
    u = get_u(t, s)
    v = get_v(t, s)
    pz = pzeta.prepare(_kint(k, u, v), *theta_pz)
    val = w * kern(t, s, k, *theta_k) * polynomial(t, s) * pz(k * u) * pz(k * v)
    out = _reduce(jnp.broadcast_to(val, shape), seg, n_k)
    if delta is not None:
        s, t, w, k, seg = delta
        shape = jnp.broadcast_shapes(s.shape, t.shape, w.shape, k.shape)
        u = get_u(t, s)
        v = get_v(t, s)
        val = (
            w
            * kern_delta(t, s, k, *theta_k)
            * polynomial(t, s)
            * pz(k * u)
            * pz(k * v)
        )
        out = out + _reduce(jnp.broadcast_to(val, shape), seg, n_k)
    return out


_quadrature = jit(_quadrature_impl, static_argnums=(0, 1, 2, 5))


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


class Integrator:
    r"""Base class for $(s, t)$ quadrature.

    Subclasses implement `nodes`; `integrate` evaluates the kernel, the
    Jacobian and both $\mathcal{P}_\zeta$ factors on those nodes and sums
    them. If the kernel has a delta-function term
    (``kernel.overline_Isq_delta``), `nodes` also returns the one-dimensional
    nodes in $s$ at each of ``kernel.t_singular``.

    Attributes
    ----------
    traceable : bool
        Whether jax can trace the integrator (jit, grad, jacfwd). An
        integrator that builds its nodes in numpy sets it to False; the sum
        then runs eagerly and `OmegaGW.jacobian` uses finite differences.
    """

    traceable = True

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        r"""Quadrature nodes for the output wavenumbers ``kvec``.

        Returns
        -------
        bulk : tuple
            ``(s, t, w, k, seg)``. With ``seg=None`` the arrays broadcast to a
            shape whose last axis is the output $k$ and every other axis is
            summed. Otherwise they are flat and ``seg`` gives the output index
            of each node.
        delta : tuple or None
            The same for the delta-function term, or None.

        ``bulk`` is None when the domain is empty at every $k$.
        """
        raise NotImplementedError

    def integrate(self, kernel, pzeta, kvec, theta_pz, theta_k):
        r"""Un-normalised $\overline{I^2}(k)$ on ``kvec``.

        [OmegaGW][sigway.spectrum.OmegaGW] multiplies the result by
        ``kernel.norm``.
        """
        kvec = jnp.asarray(kvec)
        bulk, delta = self.nodes(kernel, kvec, theta_pz, theta_k)
        if kernel.overline_Isq_delta is None:
            delta = None
        if bulk is None:
            return jnp.zeros(kvec.shape[0])
        jittable = (
            self.traceable
            and getattr(pzeta, "jittable", True)
            and getattr(kernel, "jittable", True)
        )
        core = _quadrature if jittable else _quadrature_impl
        return core(
            pzeta,
            kernel.overline_Isq,
            kernel.overline_Isq_delta,
            bulk,
            delta,
            kvec.shape[0],
            tuple(theta_pz),
            tuple(theta_k),
        )


def _delta_nodes_tensor(kernel, s, w_s, kvec, theta_k):
    """Delta-term nodes at every singular point, on a fixed $s$ rule."""
    if kernel.overline_Isq_delta is None:
        return None
    tau = jnp.asarray(kernel.t_singular(*theta_k), dtype=float)
    if tau.size == 0:
        return None
    return (
        s[None, :, None],
        tau[:, None, None],
        w_s[None, :, None],
        kvec[None, None, :],
        None,
    )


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
        s = self.s(kvec, *theta) if callable(self.s) else self.s
        t = self.t(kvec, *theta) if callable(self.t) else self.t
        s = jnp.asarray(s)
        t = jnp.asarray(t)
        if t.ndim == 1:
            t = jnp.broadcast_to(t[:, None], (t.shape[0], kvec.shape[0]))
        w_s = simpson_weights_uniform(s)
        w_t = simpson_weights_nonuniform(t)
        bulk = (
            s[:, None, None],
            t[None],
            w_s[:, None, None] * w_t[None],
            kvec[None, None, :],
            None,
        )
        return bulk, _delta_nodes_tensor(kernel, s, w_s, kvec, theta_k)


def _segment(a, b, q, wq, cluster, q_pos=None):
    """Nodes and weights on $[a, b]$ from a rule (q, wq) on $[0, 1]$.

    ``cluster`` is "a" or "b" for $t = e + (o - e) q^4$ toward that end (the
    Jacobian vanishes at the clustered end, which tames an integrable
    singularity there), "lin" for a linear map and "geo" for a geometric one.
    ``q_pos`` places the nodes where it differs from ``q``; the weights always
    follow ``q``.
    """
    if cluster == "lin":
        return a + (b - a) * q, (b - a) * wq
    if cluster == "geo":
        r = jnp.log(b / a)
        t = a * jnp.exp(r * q)
        return t, t * r * wq
    e, o = (a, b) if cluster == "a" else (b, a)
    qp = q if q_pos is None else q_pos
    return e + (o - e) * qp**4, jnp.abs(o - e) * 4.0 * q**3 * wq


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

    Node counts are fixed, so the result jit-compiles once and is
    differentiable in every parameter, including those that move $\tau$.

    Parameters
    ----------
    n_s : int
        Nodes in $s$.
    n_near : int
        Nodes in each clustered segment (rounded up to odd).
    n_far : int
        Nodes in the geometric tail (rounded up to odd).
    t_max : float or callable
        Upper limit in $t$, or ``t_max(kvec, *theta)`` returning one value per
        $k$. The integrand at output $k$ needs $t$ up to about
        $2 k_\mathrm{src}/k$ for a source at $k_\mathrm{src}$.
    t_min : float
        Lower limit in $t$; keeps the collinear corner $t = 0$, $s = 1$ off
        the grid.
    """

    def __init__(self, n_s=15, n_near=101, n_far=301, t_max=1e3, t_min=1e-5):
        self.n_s = int(n_s)
        self.n_near = int(n_near) | 1
        self.n_far = int(n_far) | 1
        self.t_max = t_max
        self.t_min = float(t_min)

    def _t_nodes(self, tau, t_max):
        qn = jnp.linspace(0.0, 1.0, self.n_near)
        wn = simpson_weights_uniform(qn)
        # the clustered end carries zero weight; move its node off tau so the
        # kernel is evaluated where it is finite
        qn_pos = qn.at[0].set(0.5 * qn[1])
        qf = jnp.linspace(0.0, 1.0, self.n_far)
        wf = simpson_weights_uniform(qf)
        lo = jnp.full_like(t_max, self.t_min)

        def clip(x):
            return jnp.clip(x, lo, t_max)

        parts = []
        if tau.size == 0:
            one = clip(jnp.ones_like(t_max))
            parts.append(_segment(lo, one, qn[:, None], wn[:, None], "lin"))
            parts.append(_segment(one, t_max, qf[:, None], wf[:, None], "geo"))
        else:
            tau = jnp.sort(tau)
            a = lo
            for i in range(tau.shape[0]):
                ti = clip(tau[i] * jnp.ones_like(t_max))
                if i + 1 < tau.shape[0]:
                    up = clip(
                        jnp.minimum(2.0 * tau[i], 0.5 * (tau[i] + tau[i + 1]))
                    )
                else:
                    up = clip(2.0 * ti)
                tb, wb = _segment(
                    a, ti, qn[:, None], wn[:, None], "b", qn_pos[:, None]
                )
                ta, wa = _segment(
                    ti, up, qn[:, None], wn[:, None], "a", qn_pos[:, None]
                )
                parts += [(tb, wb), (ta, wa)]
                a = up
            parts.append(_segment(a, t_max, qf[:, None], wf[:, None], "geo"))
        t = jnp.concatenate([p[0] for p in parts], axis=0)
        w = jnp.concatenate([p[1] for p in parts], axis=0)
        return t, w

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        t_max = self.t_max(kvec, *theta) if callable(self.t_max) else self.t_max
        t_max = jnp.broadcast_to(jnp.asarray(t_max, dtype=float), kvec.shape)
        tau = jnp.asarray(kernel.t_singular(*theta_k), dtype=float)
        t, w_t = self._t_nodes(tau, t_max)
        s = jnp.linspace(0.0, 1.0, self.n_s)
        w_s = simpson_weights_uniform(s)
        bulk = (
            s[:, None, None],
            t[None],
            w_s[:, None, None] * w_t[None],
            kvec[None, None, :],
            None,
        )
        return bulk, _delta_nodes_tensor(kernel, s, w_s, kvec, theta_k)


# ---------------------------------------------------------------------------
# Gauss-Legendre on the exact cutoff domain
# ---------------------------------------------------------------------------
def _ts_gl_grid(t_cap, cutoff, poles, n_s, n_near, n_far):
    """Flat (s, t, weight) Gauss-Legendre grid for one output k.

    The port of SIGWKernels's ``build_ts_grid``, generalised to any number of
    poles. With ``cutoff`` the domain is the triangle s in [0, min(1, t_cap -
    t)], t in [0, t_cap], with t_cap = 2 k_max/k - 1, and t segments are split
    at the kink t = t_cap - 1. Around each pole the nodes are clustered by a
    q^4 map from both sides. ``poles`` are the kernel's singular points
    inside (0, t_cap), sorted; None means the kernel has none.
    """
    if not (t_cap > 0.0):
        e = np.empty(0)
        return e, e, e

    xs, ws = leggauss(max(int(n_s), 2))
    s_out, t_out, w_out = [], [], []
    kink = t_cap - 1.0 if (cutoff and t_cap > 1.0) else -1.0

    def append_st_at_t(t, w_t):
        s_upper = min(1.0, t_cap - t) if cutoff else 1.0
        if not (s_upper > 0.0):
            return
        s_out.append(0.5 * s_upper * (1.0 + xs))
        t_out.append(np.full(xs.shape, t))
        w_out.append(w_t * 0.5 * s_upper * ws)

    def gl_seg(a, b, n):
        x, w = leggauss(max(int(n), 2))
        return 0.5 * (b - a) * (x + 1.0) + a, 0.5 * (b - a) * w

    def split_counts(n, frac):
        n = max(int(n), 4)
        left = int(round(frac * n))
        left = min(max(left, 2), n - 2)
        return left, n - left

    def append_t_segment(a, b, n):
        tn, tw = gl_seg(a, b, n)
        for ti, wi in zip(tn, tw):
            append_st_at_t(ti, wi)

    def append_t(a, b, n):
        if a < kink < b:
            n_left, n_right = split_counts(n, (kink - a) / (b - a))
            append_t_segment(a, kink, n_left)
            append_t_segment(kink, b, n_right)
        else:
            append_t_segment(a, b, n)

    def append_t_at_endpoint(endpoint, outer, below, n):
        length = (endpoint - outer) if below else (outer - endpoint)
        if not (length > 0.0):
            return

        def append_q_segment(q_a, q_b, n_q):
            qn, qw = gl_seg(q_a, q_b, n_q)
            for q, wq in zip(qn, qw):
                q2 = q * q
                delta = length * q2 * q2
                t = endpoint - delta if below else endpoint + delta
                append_st_at_t(t, wq * 4.0 * length * q2 * q)

        lo, hi = min(endpoint, outer), max(endpoint, outer)
        if lo < kink < hi:
            q_kink = (abs(kink - endpoint) / length) ** 0.25
            n_near_q, n_outer_q = split_counts(n, q_kink)
            append_q_segment(0.0, q_kink, n_near_q)
            append_q_segment(q_kink, 1.0, n_outer_q)
        else:
            append_q_segment(0.0, 1.0, n)

    if poles is None:
        append_t(0.0, t_cap, 2 * n_near + n_far)
    elif not poles:
        append_t(0.0, t_cap, 2 * n_near)
    else:
        lower = 0.0
        for i, tau in enumerate(poles):
            nxt = poles[i + 1] if i + 1 < len(poles) else None
            upper = min(2.0 * tau, t_cap)
            if nxt is not None:
                upper = min(upper, 0.5 * (tau + nxt))
            append_t_at_endpoint(tau, lower, True, n_near)
            append_t_at_endpoint(tau, upper, False, n_near)
            lower = upper
        if t_cap > lower:
            append_t(lower, t_cap, n_far)

    if not s_out:
        e = np.empty(0)
        return e, e, e
    return np.concatenate(s_out), np.concatenate(t_out), np.concatenate(w_out)


class GaussLegendreIntegrator(Integrator):
    r"""Gauss-Legendre quadrature, clustered at the kernel's singular points.

    With a source cutoff ``k_max`` it integrates the exact triangular domain
    $s \in [0, \min(1, t_\mathrm{cap} - t)]$, $t \in [0, t_\mathrm{cap}]$,
    $t_\mathrm{cap} = 2k_\mathrm{max}/k - 1$, removing the error of a grid that
    cuts across the support edge. Around each singular point $\tau$ in
    ``kernel.t_singular`` the nodes are clustered from both sides by a $q^4$
    map, from the previous point (or 0) below and up to $2\tau$ above; the
    rest of the domain gets ``n_far`` plain nodes. For a single singular
    point this is the grid of SIGWKernels's own ``build_ts_grid``.

    The grid is built per $k$ in numpy and its size depends on $k$ and the
    parameters, so the sum runs eagerly; for jit and gradients use
    [SimpsonIntegrator][sigway.integrators.SimpsonIntegrator].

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

    traceable = False

    def __init__(self, k_max=None, n_s=5, n_near=40, n_far=20, t_max=None):
        if k_max is None and t_max is None:
            raise ValueError("Give k_max (source cutoff) or t_max.")
        self.k_max = k_max
        self.n_s = n_s
        self.n_near = n_near
        self.n_far = n_far
        self.t_max = t_max

    def nodes(self, kernel, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        kvec_np = np.asarray(kvec, dtype=float)
        cutoff = self.k_max is not None
        if cutoff:
            k_max = (
                self.k_max(kvec, *theta) if callable(self.k_max) else self.k_max
            )
            t_caps = 2.0 * float(k_max) / kvec_np - 1.0
        else:
            t_caps = np.full(kvec_np.shape, float(self.t_max))
        tau_all = sorted(float(x) for x in kernel.t_singular(*theta_k))
        has_poles = bool(tau_all)
        delta = kernel.overline_Isq_delta is not None

        xs, ws = leggauss(max(int(self.n_s), 2))
        bulk = ([], [], [], [])
        dlt = ([], [], [], [])
        for i, t_cap in enumerate(t_caps):
            poles = [x for x in tau_all if 0.0 < x < t_cap]
            s, t, w = _ts_gl_grid(
                t_cap,
                cutoff,
                poles if has_poles else None,
                self.n_s,
                self.n_near,
                self.n_far,
            )
            if s.size:
                for lst, arr in zip(bulk, (s, t, w, np.full(s.shape, i))):
                    lst.append(arr)
            if delta:
                for tau in poles:
                    s_up = min(1.0, t_cap - tau) if cutoff else 1.0
                    ds = 0.5 * s_up * (1.0 + xs)
                    for lst, arr in zip(
                        dlt,
                        (
                            ds,
                            np.full(ds.shape, tau),
                            0.5 * s_up * ws,
                            np.full(ds.shape, i),
                        ),
                    ):
                        lst.append(arr)

        def pack(parts):
            if not parts[0]:
                return None
            s, t, w, seg = (np.concatenate(p) for p in parts)
            seg = seg.astype(int)
            return (
                jnp.asarray(s),
                jnp.asarray(t),
                jnp.asarray(w),
                jnp.asarray(kvec_np[seg]),
                jnp.asarray(seg),
            )

        return pack(bulk), pack(dlt)
