"""The weighted sum shared by every integrator, and the Integrator base."""

import jax
import jax.numpy as jnp
from jax import jit

from sigway.kernels import get_u, get_v, polynomial

jax.config.update("jax_enable_x64", True)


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
    bulk, res = integrator.nodes(kernel, kvec, theta_pz, theta_k)
    s, t, _, k = bulk
    pz = pzeta.prepare(_kint(k, get_u(t, s), get_v(t, s)), *theta_pz)
    out = _weighted_sum(kernel.overline_Isq, pz, bulk, theta_k)
    if res is not None:
        out = out + _weighted_sum(
            kernel.overline_Isq_resonance, pz, res, theta_k
        )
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
        resonance : tuple or None
            The same for the resonance term of the kernel at its singular
            points, or None if the kernel has none.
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


def _core_widths(kernel, theta_k):
    """Half-width of the core at each singular point, in their sorted order."""
    tau = jnp.asarray(kernel.t_singular(*theta_k), dtype=float)
    core = jnp.asarray(kernel.t_core(*theta_k), dtype=float)
    if core.size == 0:
        return jnp.zeros_like(tau)
    return core[jnp.argsort(tau)]


def _resonance_nodes_on_s_rule(kernel, s, w_s, kvec, theta_k):
    """Resonance-term nodes at every singular point, on a fixed $s$ rule."""
    if kernel.overline_Isq_resonance is None:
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
