r"""Numerical integration strategies for scalar-induced gravitational waves.

This module performs the double integral over the two internal momenta $s$ and
$t$ that appears in the standard expression for the SIGW tensor power spectrum.
All physics assumptions about the primordial curvature power spectrum
$\mathcal{P}_\zeta$ live here (specifically the Gaussian, two-point assumption
expressed as two $\mathcal{P}_\zeta$ factors in the integrand), keeping the
kernel and perturbation modules free of quadrature details.

[SimpsonIntegrator][sigway.integrators.SimpsonIntegrator] is the primary
concrete strategy: it applies composite Simpson quadrature on user-supplied
$s$ and $t$ grids.

See [Theory: the $(s,t)$
reparameterisation](../theory/index.md#in-the-codes-st-variables)
for how $(s,t)$ relate to the physical momenta and the form of the integrand.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

import jax
import jax.numpy as jnp
from jax import jit

from sigway.kernels import get_u, get_v, polynomial
from sigway.utils import simpson_uniform, simpson_nonuniform

jax.config.update("jax_enable_x64", True)

__all__ = ["Integrator", "SimpsonIntegrator"]


def _kint(kvec, u, v):
    """Wavenumber grid spanning the range $ku$ to $kv$ needed by the spectrum.

    Used only when the scalar-perturbation spectrum is backed by a numerical
    solver (e.g. Mukhanov-Sasaki) and needs an interpolation grid; analytic
    spectra ignore this helper.
    """
    lo = jnp.minimum(u.min(), v.min()) * kvec.min()
    hi = jnp.maximum(u.max(), v.max()) * kvec.max()
    return jnp.geomspace(lo, hi, 100)


def _simpson_constant_impl(pzeta, kernel_fn, s, t, kvec, theta_pz, theta_k):
    """2-D Simpson integral over $(s, t)$ for a smooth (non-resonant) kernel.

    Returns an array of shape ``(nk,)`` containing the un-normalised tensor
    power spectrum at each wavenumber.
    """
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
    r"""2-D integral for the smooth kernel plus a 1-D resonant slice at
    fixed $t$.

    Used when a kernel (e.g. the constant equation-of-state kernel near a
    resonant feature) contributes a delta-like peak at a specific value
    $t = t_\mathrm{res}$.  The smooth 2-D part and the resonant 1-D part are
    evaluated separately and summed.
    """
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
    r"""Abstract base class for SIGW double-integral strategies.

    An integrator performs the numerical double integral over the two rescaled
    internal momenta $s \in [0, 1]$ and $t \in [0, \infty)$ that defines the
    scalar-induced gravitational-wave tensor power spectrum.  Given a
    [Kernel][sigway.kernels.Kernel] (which encodes the radiation-transfer
    physics) and a primordial scalar power spectrum
    [ScalarPerturbations][sigway.perturbations.ScalarPerturbations], it returns
    the un-normalised tensor power spectrum on a wavenumber grid.

    The global normalisation prefactor (``kernel.norm``), the conversion between
    frequency and wavenumber, and any output upsampling are applied by
    [OmegaGW][sigway.spectrum.OmegaGW] after calling this method.

    Subclasses must override ``integrate``.

    Methods
    -------
    integrate(kernel, pzeta, kvec, theta_pz, theta_k)
        Evaluate the un-normalised tensor power spectrum on ``kvec``.
        Must be implemented by every concrete subclass.
    """

    def integrate(self, kernel, pzeta, kvec, theta_pz, theta_k):
        raise NotImplementedError


class SimpsonIntegrator(Integrator):
    r"""2-D Simpson quadrature over the $(s, t)$ momentum plane (Gaussian
    spectrum).

    This integrator performs the double integral that enters the scalar-induced
    gravitational-wave energy density.  It assumes a **Gaussian** primordial
    curvature perturbation, so the integrand contains the product of two copies
    of the dimensionless scalar power spectrum $\mathcal{P}_\zeta$:

    $$
    \overline{I^2}(k) = \int_0^1 ds \int_0^\infty dt \;
        \overline{I^2}(t, s, k) \cdot J(t, s)
        \cdot \mathcal{P}_\zeta(ku) \cdot \mathcal{P}_\zeta(kv),
    $$

    where the dimensionless internal momenta are defined by

    $$
    u = \frac{t + s + 1}{2}, \qquad v = \frac{t - s + 1}{2},
    $$

    and $J(t, s)$ is the Jacobian of the $(u, v) \to (s, t)$ change of
    variables (see [polynomial][sigway.kernels.polynomial]).

    The integral is discretised on user-supplied grids for $s$ and $t$ and
    evaluated with composite Simpson quadrature.  Grid choice matters
    physically: the integrand peaks near $t \approx 1$, so the $t$-grid should
    be **linear** below 1 (to resolve the peak) and **geometric** above 1 (to
    cover the slowly-decaying tail efficiently).  A few hundred points total
    is typically sufficient.

    If the [Kernel][sigway.kernels.Kernel] declares a resonant feature at a
    specific value $t_\mathrm{res}$ (``kernel.resonant_t`` is set), an
    additional 1-D Simpson integral over $s$ at that fixed $t$ slice is
    computed and added to the 2-D result.

    Parameters
    ----------
    s : array_like or callable
        Quadrature nodes for the momentum variable $s \in [0, 1]$.
        May be a fixed 1-D array or a callable ``s(kvec, *theta)`` returning
        a 1-D array, where ``theta`` collects all physical parameters
        ``(*theta_pz, *theta_k)``.  A callable is useful when the required
        $s$-resolution depends on the spectral peak position.
    t : array_like or callable
        Quadrature nodes for the momentum variable $t \in [0, \infty)$.
        May be a fixed 1-D array, a 2-D array of shape ``(nt, nk)`` providing
        a separate node sequence per wavenumber, or a callable
        ``t(kvec, *theta)`` returning either shape.  When a 1-D array is
        provided it is broadcast internally to ``(nt, nk)`` so that the
        non-uniform Simpson rule over $t$ applies consistently at every $k$.
        A $k$-dependent grid is useful for tracking a spectral feature whose
        relevant $t$-range shifts with $k$.

    Attributes
    ----------
    s : array_like or callable
        The $s$-grid as supplied at construction time.
    t : array_like or callable
        The $t$-grid as supplied at construction time.

    Methods
    -------
    integrate(kernel, pzeta, kvec, theta_pz, theta_k)
        Evaluate the un-normalised tensor power spectrum on ``kvec``.

    Examples
    --------
    Build a `SimpsonIntegrator` with a hybrid $t$-grid that is linear near the
    integrand peak ($t \lesssim 1$) and geometric in the tail ($t \gtrsim 1$):

    >>> import jax.numpy as jnp
    >>> from sigway.integrators import SimpsonIntegrator
    >>> s = jnp.linspace(0.0, 1.0, 10)
    >>> t = jnp.concatenate([jnp.linspace(1e-5, 0.999, 200),
    ...                      jnp.geomspace(1.0, 1e3, 800)])
    >>> integ = SimpsonIntegrator(s, t)   # or pass s=, t= straight to OmegaGW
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
        r"""Evaluate the un-normalised tensor power spectrum
        $\overline{I^2}(k)$.

        Resolves the $s$ and $t$ grids (evaluating them as callables if
        needed),
        then performs the composite Simpson quadrature over both momentum
        variables and returns the result on the requested wavenumber grid.

        For analytic primordial spectra (``pzeta.jittable = True``) the
        quadrature is compiled at first call and reused for subsequent calls
        with
        different physical parameters at the same array shapes, making parameter
        scans fast.  Spectra computed by the Mukhanov-Sasaki solver run the same
        quadrature without compilation.

        Parameters
        ----------
        kernel : Kernel
            A [Kernel][sigway.kernels.Kernel] instance providing the
            radiation-transfer function $\overline{I^2}(t, s, k)$.  If the
            kernel has a resonant feature it additionally provides
            ``overline_Isq_resonant`` and ``resonant_t``.
        pzeta : ScalarPerturbations
            The primordial scalar power spectrum
            $\mathcal{P}_\zeta(k)$.  Its ``prepare`` method returns a
            callable that evaluates $\mathcal{P}_\zeta$ on an arbitrary
            wavenumber array.
        kvec : array_like, shape (nk,)
            Wavenumber grid at which $\overline{I^2}(k)$ is evaluated.
            Units must be consistent with those used by ``kernel`` and
            ``pzeta``.
        theta_pz : tuple
            Physical parameter values for the scalar power spectrum (e.g.
            amplitude, tilt, peak scale).
        theta_k : tuple
            Physical parameter values for the kernel (e.g. equation-of-state
            parameter $w$).

        Returns
        -------
        jax.Array, shape (nk,)
            Un-normalised tensor power spectrum values $\overline{I^2}(k)$ at
            each wavenumber in ``kvec``.  [OmegaGW][sigway.spectrum.OmegaGW]
            multiplies by ``kernel.norm`` and the standard prefactors to produce
            $\Omega_\mathrm{GW}(f)$.
        """
        theta = (*theta_pz, *theta_k)
        s, t = self._grids(kvec, theta)
        # eager path if EITHER component is non-jittable (the MS solver on the
        # perturbation side, or a C++-backed kernel like FiniteTransitionKernel).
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

    Faithful numpy port of SIGWKernels's ``build_ts_grid``: the exact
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

    A faithful port of SIGWKernels's ``build_ts_grid``: it integrates the
    exact triangular domain s in [0, min(1, t_cap - t)], t in [0, t_cap] with
    t_cap = 2 k_max/k - 1, with t outermost and GL nodes clustered (q^4 map)
    around the resonance at ``t_pole`` (default sqrt(3)-1, the SIGW
    sound-horizon pole). This removes the three error sources of Simpson on
    resonant + cutoff kernels (eMD, finite_transition): the heaviside-step at the
    domain edge, the unresolved (log)^2 resonance, and the k-dependent stepping
    from crossing the pole one grid row at a time.

    The whole (s, t) grid for every output k is evaluated in a single call to
    ``kernel.overline_Isq`` (one batched C++ solve for FiniteTransitionKernel), then
    summed per k. Runs eagerly (the grid shape is data-dependent), so it does
    not jit-trace -- intended for the resonant/cutoff kernels, which are eager
    anyway; ``SimpsonIntegrator`` remains the jit-friendly default elsewhere.

    Parameters
    ----------
    k_max : float or callable
        Source cutoff in the same units as ``kvec`` (= 2*pi*f). A callable
        receives ``(kvec, *theta)``.
    n_s, n_t_pole, n_t_far : int
        Gauss-Legendre node counts (match SIGWKernels's defaults).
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
