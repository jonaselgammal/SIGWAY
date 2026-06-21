"""Integration strategies that turn a Kernel + ScalarPerturbations into the
(un-normalised) tensor power spectrum integral.

The numerical method is a *strategy*: ``SimpsonIntegrator`` is the current
fixed-grid (s, t) Simpson quadrature; an ``FFTIntegrator`` (convolution-based,
for non-Gaussianities) is a future sibling. The Gaussian "two P_zeta factors"
assumption lives here, in SimpsonIntegrator, not in the base, so the FFT/NG
strategy can replace it without touching the kernels or perturbations.

Each integrand core is written once as ``*_impl`` and also exposed jit-ed (the
kernel/perturbation callables are static arguments). Jit-able perturbations
(analytic spectra) run through the jit-ed core -- it compiles once and re-runs
without retracing when only the parameter values change at fixed shapes. The MS
solver is not jit-able (scipy splines), so that path runs the plain ``*_impl``
eagerly.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

import jax
import jax.numpy as jnp
from jax import jit

from sigway.kernels import get_u, get_v, polynomial
from sigway.utils import simpson_uniform, simpson_nonuniform

jax.config.update("jax_enable_x64", True)


def _kint(kvec, u, v):
    """Wavenumber grid spanning the (k u, k v) range a P_zeta is sampled on.

    Only used by perturbations whose ``prepare`` interpolates (the MS solver);
    analytic spectra ignore it.
    """
    lo = jnp.minimum(u.min(), v.min()) * kvec.min()
    hi = jnp.maximum(u.max(), v.max()) * kvec.max()
    return jnp.geomspace(lo, hi, 100)


def _simpson_constant_impl(pzeta, kernel_fn, s, t, kvec, theta_pz, theta_k):
    """Double (s, t) Simpson integral for a smooth kernel. Returns (nk,)."""
    ss = s[:, None, None]
    tt = t[None, :, :]
    k = kvec[None, None, :]
    u = get_u(tt, ss)
    v = get_v(tt, ss)
    pz = pzeta.prepare(_kint(kvec, u, v), *theta_pz)
    integ = (
        kernel_fn(tt, ss, k, *theta_k)
        * polynomial(tt, ss)
        * pz(k * u)
        * pz(k * v)
    )
    return simpson_nonuniform(simpson_uniform(integ, s), t)


_simpson_constant = jit(_simpson_constant_impl, static_argnums=(0, 1))


def _simpson_transitioning_impl(
    pzeta, kern_smooth, kern_res, t_res, s, t, kvec, theta_pz, theta_k
):
    """Smooth (s, t) part plus a resonant 1-D (s) slice at fixed t = t_res."""
    ss = s[:, None, None]
    tt = t[None, :, :]
    k = kvec[None, None, :]
    u = get_u(tt, ss)
    v = get_v(tt, ss)
    pz = pzeta.prepare(_kint(kvec, u, v), *theta_pz)
    lv = (
        kern_smooth(tt, ss, k, *theta_k)
        * polynomial(tt, ss)
        * pz(k * u)
        * pz(k * v)
    )
    lv_int = simpson_nonuniform(simpson_uniform(lv, s), t)

    s2 = s[:, None]
    kr = kvec[None, :]
    ur = get_u(t_res, s2)
    vr = get_v(t_res, s2)
    rv = (
        kern_res(t_res, s2, kr, *theta_k)
        * polynomial(t_res, s2)
        * pz(kr * ur)
        * pz(kr * vr)
    )
    return lv_int + simpson_uniform(rv, s)


_simpson_transitioning = jit(
    _simpson_transitioning_impl, static_argnums=(0, 1, 2, 3)
)


class Integrator:
    """Base class for emission integrators (the numerical method).

    Subclasses implement ``integrate(kernel, pzeta, kvec, theta_pz, theta_k)``
    returning the un-normalised tensor power spectrum on ``kvec``. The
    normalisation (``kernel.norm``) and the f<->k / upsampling orchestration are
    applied by the top-level ``OmegaGW`` model, not here.
    """

    def integrate(self, kernel, pzeta, kvec, theta_pz, theta_k):
        raise NotImplementedError


class SimpsonIntegrator(Integrator):
    """Fixed-grid (s, t) Simpson quadrature (Gaussian, two P_zeta factors).

    ``s`` and ``t`` are either arrays or callables ``grid(kvec, *theta)`` (theta
    is the full ordered parameter vector). A kernel that declares ``resonant_t``
    gets its resonant slice added. The jit-ed core is used for jit-able
    perturbations; non-jit-able ones (the MS solver) run the plain core eagerly.
    """

    def __init__(self, s, t):
        self.s = s
        self.t = t

    def _grids(self, kvec, theta):
        s = self.s(kvec, *theta) if callable(self.s) else self.s
        t = self.t(kvec, *theta) if callable(self.t) else self.t
        t = jnp.asarray(t)
        if t.ndim == 1:
            # a single t grid shared across all k -> broadcast to (nt, nk)
            t = jnp.broadcast_to(
                t[:, None], (t.shape[0], jnp.asarray(kvec).shape[0])
            )
        return jnp.asarray(s), t

    def integrate(self, kernel, pzeta, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        s, t = self._grids(kvec, theta)
        # eager path if EITHER component is non-jittable (the MS solver on the
        # perturbation side, or a C++-backed kernel like PoltergeistKernel).
        jittable = getattr(pzeta, "jittable", True) and getattr(
            kernel, "jittable", True
        )
        if kernel.resonant_t:
            core = (
                _simpson_transitioning
                if jittable
                else _simpson_transitioning_impl
            )
            return core(
                pzeta,
                kernel.overline_Isq,
                kernel.overline_Isq_resonant,
                kernel.resonant_t[0],
                s,
                t,
                kvec,
                theta_pz,
                theta_k,
            )
        core = _simpson_constant if jittable else _simpson_constant_impl
        return core(pzeta, kernel.overline_Isq, s, t, kvec, theta_pz, theta_k)


# ---------------------------------------------------------------------------
# Pole-aware Gauss-Legendre (s, t) quadrature
# ---------------------------------------------------------------------------
def _ts_gl_grid(k, k_max, n_s, n_t_pole, n_t_far, t_pole):
    """Flat (s, t, weight) Gauss-Legendre grid for one output k.

    Faithful numpy port of PoltergeistNet's ``build_ts_grid``: the exact
    triangular cutoff domain s in [0, min(1, t_cap - t)], t in [0, t_cap] with
    t_cap = 2 k_max/k - 1, t integrated outermost (so the resonance stays a
    fixed quadrature boundary), GL nodes clustered toward the pole at t_pole via
    a q^4 map, and t-segments split at the s-domain kink t = t_cap - 1.

    Returns three 1-D arrays (s, t, weights); empty when the domain has no
    measure (k >= 2 k_max). When ``t_pole`` is None the clustering is disabled
    (plain GL), useful for non-resonant kernels.
    """
    t_cap = 2.0 * k_max / k - 1.0
    if not (t_cap > 0.0):
        e = np.empty(0)
        return e, e, e

    xs, ws = leggauss(max(int(n_s), 2))  # inner s rule on [-1, 1]
    s_out, t_out, w_out = [], [], []
    t_width_kink = t_cap - 1.0 if t_cap > 1.0 else -1.0

    def append_st_at_t(t, w_t):
        s_upper = min(1.0, t_cap - t)
        if not (s_upper > 0.0):
            return
        s = 0.5 * s_upper * (1.0 + xs)
        w_s = 0.5 * s_upper * ws
        s_out.append(s)
        t_out.append(np.full(s.shape, t))
        w_out.append(w_t * w_s)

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
        if a < t_width_kink < b:
            n_left, n_right = split_counts(n, (t_width_kink - a) / (b - a))
            append_t_segment(a, t_width_kink, n_left)
            append_t_segment(t_width_kink, b, n_right)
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
                jac = 4.0 * length * q2 * q
                append_st_at_t(t, wq * jac)

        lo, hi = min(endpoint, outer), max(endpoint, outer)
        if lo < t_width_kink < hi:
            q_kink = (abs(t_width_kink - endpoint) / length) ** 0.25
            n_near, n_outer = split_counts(n, q_kink)
            append_q_segment(0.0, q_kink, n_near)
            append_q_segment(q_kink, 1.0, n_outer)
        else:
            append_q_segment(0.0, 1.0, n)

    if t_pole is None:
        append_t(0.0, t_cap, 2 * n_t_pole + n_t_far)
    elif t_cap <= t_pole:
        append_t(0.0, t_cap, 2 * n_t_pole)
    elif t_cap <= 2.0 * t_pole:
        append_t_at_endpoint(t_pole, 0.0, True, n_t_pole)
        append_t_at_endpoint(t_pole, t_cap, False, n_t_pole)
    else:
        append_t_at_endpoint(t_pole, 0.0, True, n_t_pole)
        append_t_at_endpoint(t_pole, 2.0 * t_pole, False, n_t_pole)
        append_t(2.0 * t_pole, t_cap, n_t_far)

    if not s_out:
        e = np.empty(0)
        return e, e, e
    return (
        np.concatenate(s_out),
        np.concatenate(t_out),
        np.concatenate(w_out),
    )


class GaussLegendreIntegrator(Integrator):
    """Pole-aware Gauss-Legendre (s, t) quadrature on the exact cutoff domain.

    A faithful port of PoltergeistNet's ``build_ts_grid``: it integrates the
    exact triangular domain s in [0, min(1, t_cap - t)], t in [0, t_cap] with
    t_cap = 2 k_max/k - 1, with t outermost and GL nodes clustered (q^4 map)
    around the resonance at ``t_pole`` (default sqrt(3)-1, the SIGW
    sound-horizon pole). This removes the three error sources of Simpson on
    resonant + cutoff kernels (eMD, poltergeist): the heaviside-step at the
    domain edge, the unresolved (log)^2 resonance, and the k-dependent stepping
    from crossing the pole one grid row at a time.

    The whole (s, t) grid for every output k is evaluated in a single call to
    ``kernel.overline_Isq`` (one batched C++ solve for PoltergeistKernel), then
    summed per k. Runs eagerly (the grid shape is data-dependent), so it does
    not jit-trace -- intended for the resonant/cutoff kernels, which are eager
    anyway; ``SimpsonIntegrator`` remains the jit-friendly default elsewhere.

    Parameters
    ----------
    k_max : float or callable
        Source cutoff in the same units as ``kvec`` (= 2*pi*f). A callable
        receives ``(kvec, *theta)``.
    n_s, n_t_pole, n_t_far : int
        Gauss-Legendre node counts (match PoltergeistNet's defaults).
    t_pole : float or None
        Resonance to cluster toward; None disables clustering (plain GL).
    """

    def __init__(
        self, k_max, n_s=5, n_t_pole=40, n_t_far=20, t_pole=3.0**0.5 - 1.0
    ):
        self.k_max = k_max
        self.n_s = n_s
        self.n_t_pole = n_t_pole
        self.n_t_far = n_t_far
        self.t_pole = t_pole

    def integrate(self, kernel, pzeta, kvec, theta_pz, theta_k):
        theta = (*theta_pz, *theta_k)
        kvec = np.asarray(kvec, dtype=float)
        k_max = self.k_max(kvec, *theta) if callable(self.k_max) else self.k_max

        # Build every k's grid and concatenate into one flat node list so the
        # kernel (and its C++ solve) is evaluated exactly once.
        s_parts, t_parts, w_parts, k_parts, counts = [], [], [], [], []
        for ki in kvec:
            s, t, w = _ts_gl_grid(
                float(ki), float(k_max), self.n_s, self.n_t_pole,
                self.n_t_far, self.t_pole,
            )
            counts.append(s.size)
            if s.size:
                s_parts.append(s)
                t_parts.append(t)
                w_parts.append(w)
                k_parts.append(np.full(s.shape, ki))

        if not s_parts:
            return jnp.zeros(kvec.shape[0])

        s_all = jnp.asarray(np.concatenate(s_parts))
        t_all = jnp.asarray(np.concatenate(t_parts))
        w_all = jnp.asarray(np.concatenate(w_parts))
        k_all = jnp.asarray(np.concatenate(k_parts))

        u = get_u(t_all, s_all)
        v = get_v(t_all, s_all)
        pz = pzeta.prepare(_kint(k_all, u, v), *theta_pz)
        integ = (
            w_all
            * kernel.overline_Isq(t_all, s_all, k_all, *theta_k)
            * polynomial(t_all, s_all)
            * pz(k_all * u)
            * pz(k_all * v)
        )
        integ = np.asarray(integ)

        # Segment-sum back to one value per output k.
        out = np.zeros(kvec.shape[0])
        off = 0
        for i, n in enumerate(counts):
            if n:
                out[i] = integ[off:off + n].sum()
                off += n
        return jnp.asarray(out)
