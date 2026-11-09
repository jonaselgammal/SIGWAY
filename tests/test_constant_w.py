"""Constant equation-of-state kernel (ConstantWKernel).

The kernel evaluates the associated-Legendre transfer function through a
precomputed Chebyshev interpolant (sigway.special). These tests pin the two
properties that matter:

1. *correctness of the approximation*: the Chebyshev kernel reproduces the
   kernel assembled from the exact hypergeometric series (legendre_series,
   exact to ~1e-15 per point) -- so the speed trick did not cost accuracy where
   the integrand has weight;
2. *the physical limit*: at w = 1/3 (b = 0) the kernel and the resulting
   Omega_GW(f) reduce to the radiation-domination kernel / model.

The exact series is the independent reference (it shares no code with the
Chebyshev path). Accuracy is asserted where the kernel actually contributes:
the deep tails (>~4 orders below peak) are allowed to be looser since they are
physically irrelevant and the series itself underflows there.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from sigway.kernels import (  # noqa: E402
    ConstantWKernel,
    RadiationKernel,
    Kernel,
    I_sq_w,
    I_sq_RD,
    get_u,
    get_v,
    gamma_jax,
)
from sigway.special import (  # noqa: E402
    PplusP_jax,
    QplusQ_jax,
    QLplusQL_jax,
)
from sigway.spectrum import OmegaGW  # noqa: E402
import _sigway_configs as C  # noqa: E402


# --- independent exact oracle (hypergeometric series, no Chebyshev) ---------
def _term_exact(b, ay):
    """The Legendre combination ``term(b, |y|)`` from the exact series (jax)."""
    lt = ay < 1.0
    ay_lt = jnp.where(lt, ay, 0.5)  # safe in-domain args for each branch
    ay_gt = jnp.where(lt, 2.0, ay)
    return jnp.where(
        lt,
        PplusP_jax(b, ay_lt) + 4 / jnp.pi**2 * QplusQ_jax(b, ay_lt),
        4 / jnp.pi**2 * QLplusQL_jax(b, ay_gt),
    )


def _isq_w_exact_core(t, s, w):
    """overline I^2 for constant w, exact series -- jit-able (jax only)."""
    b = (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
    u = get_u(t, s)
    v = get_v(t, s)
    y = 1.0 - (1.0 - w * (u - v) ** 2) / (2.0 * w * u * v)
    G = jnp.abs(1.0 - y**2) ** b * _term_exact(b, jnp.abs(y))
    const_b = (
        (1.0 + b) ** (-2.0 * (1.0 + b))
        * 4.0 ** (2.0 * b)
        * gamma_jax(b + 1.5) ** 4
        * ((b + 2.0) / (2.0 * b + 3.0)) ** 2
    )
    return 2.0 * const_b / (w**2 * u**2 * v**2) * G


#: Reference scale for the (k/k_ref)^{-2b} factor. Its value is arbitrary for
#: these tests: at w = 1/3 the factor is identically 1, and wherever two
#: kernels are compared both carry the same one, so it cancels.
K_REF = 1e-2


class _ExactWKernel(ConstantWKernel):
    """Reference constant-w kernel using the exact series (slow; tests only).

    Subclasses the kernel under test so that both sides share `norm`, EOS
    factor included; only `overline_Isq` differs.
    """

    def overline_Isq(self, t, s, k, w):
        return _isq_w_exact_core(t, s, w)


def _grid():
    s = jnp.linspace(0.0, 1.0, 30)
    t = jnp.geomspace(1e-3, 50.0, 40)
    S, T = jnp.meshgrid(s, t)
    return T, S, jnp.array(1.0)


# --- structure --------------------------------------------------------------
def test_kernel_metadata():
    """ConstantWKernel declares the w parameter and RD-matching defaults."""
    ker = ConstantWKernel(K_REF)
    assert isinstance(ker, Kernel)
    assert ker.param_names == ("w",)
    assert ker.k_dependent is False
    assert ker.resonant_t == ()
    # default normalisation matches RadiationKernel (so w=1/3 is continuous)
    k = jnp.geomspace(1e-3, 1.0, 5)
    # at w = 1/3 the EOS factor (k/k_ref)^{-2b} is identically 1, so the
    # prefactor must coincide with RadiationKernel's
    rd_norm = np.array(RadiationKernel().norm(k))
    assert np.allclose(np.array(ker.norm(k, 1.0 / 3.0)), rd_norm)


# --- approximation accuracy vs the exact series -----------------------------
@pytest.mark.parametrize("w", [0.15, 0.5, 0.8])
def test_cheby_matches_exact_series(w):
    """Chebyshev kernel == exact-series kernel (bulk; localised spikes wash out
    in the integral, see test_omega_w_matches_exact_series)."""
    T, S, k = _grid()
    got = np.array(I_sq_w(T, S, k, w))
    ref = np.array(_isq_w_exact_core(T, S, w))
    finite = np.isfinite(ref) & (ref > 0)
    rel = np.abs(got[finite] / ref[finite] - 1.0)
    assert np.nanmedian(rel) < 1e-3
    assert np.nanpercentile(rel, 95) < 1e-2


def test_w_third_reduces_to_radiation_pointwise():
    """I_sq_w(w=1/3) == I_sq_RD where the radiation kernel has weight."""
    T, S, k = _grid()
    rd = np.array(I_sq_RD(T, S, k))
    w13 = np.array(I_sq_w(T, S, k, 1.0 / 3.0))
    big = rd > rd.max() * 1e-2  # frequencies that carry the integral
    rel = np.abs(w13[big] / rd[big] - 1.0)
    assert np.nanmedian(rel) < 1e-3
    assert np.nanpercentile(rel, 95) < 1e-2


# --- end-to-end Omega_GW ----------------------------------------------------
def _lognormal_model(kernel, f=None):
    cfg = C.ANALYTIC_CONFIGS["lognormal_rd"]
    pert = C.perturbations_for("lognormal_rd")
    # the t-grid callable must absorb the extra kernel parameter w
    t = lambda kk, *a: C.t_ln(kk, *a[:3])  # noqa: E731
    model = OmegaGW(
        pert,
        kernel,
        s=jnp.array(cfg["s"]),
        t=t,
        f=jnp.array(cfg["f"]) if f is None else f,
        upsample=True,
    )
    return model, cfg


def _lognormal_constw_model():
    return _lognormal_model(ConstantWKernel(K_REF))


def test_omega_w_third_matches_radiation_model():
    """OmegaGW(ConstantW, w=1/3) reproduces the radiation OmegaGW (bulk)."""
    model, cfg = _lognormal_constw_model()
    f = jnp.array(cfg["f"])
    o_w = np.array(model(f, *cfg["params"], 1.0 / 3.0))
    o_rd = np.array(C.build_model("lognormal_rd")(f, *cfg["params"]))
    bulk = o_rd > o_rd.max() * 1e-2  # physically relevant frequencies
    rel = np.abs(o_w[bulk] / o_rd[bulk] - 1.0)
    assert np.nanmax(rel) < 1e-3
    assert np.nanmedian(rel) < 1e-4


def test_omega_w_matches_exact_series():
    """OmegaGW(Chebyshev) reproduces OmegaGW(exact series) at w != 1/3.

    This is the gold-standard accuracy check: the localised pointwise spikes of
    the Chebyshev fit are integrated away, so the observable agrees tightly.
    Uses a reduced f-grid because the exact-series kernel is slow (the lockstep
    while_loop the Chebyshev path exists to avoid).
    """
    f = jnp.geomspace(1e-4, 5e-2, 40)
    m_cheby, cfg = _lognormal_model(ConstantWKernel(K_REF), f=f)
    m_exact, _ = _lognormal_model(_ExactWKernel(K_REF), f=f)
    w = 0.45
    o_c = np.array(m_cheby(f, *cfg["params"], w))
    o_e = np.array(m_exact(f, *cfg["params"], w))
    bulk = o_e > o_e.max() * 1e-2
    rel = np.abs(o_c[bulk] / o_e[bulk] - 1.0)
    assert np.nanmax(rel) < 2e-3
    assert np.nanmedian(rel) < 5e-4


def test_omega_w_differentiable_in_w():
    """d Omega_GW / dw is finite, nonzero and FD-consistent in the bulk.

    jacfwd is the correct smooth-within-branch derivative; central FD is looser
    here because a few grid points cross the y=1 branch split as w varies.
    """
    model, cfg = _lognormal_constw_model()
    f = jnp.array(cfg["f"])
    w0 = 0.4

    def omega(w):
        return model(f, *cfg["params"], w)

    jac = np.array(jax.jacfwd(omega)(w0))
    assert np.all(np.isfinite(jac))
    assert np.nanmax(np.abs(jac)) > 0.0
    h = 1e-4
    fd = (np.array(omega(w0 + h)) - np.array(omega(w0 - h))) / (2 * h)
    peak = np.nanmax(np.abs(fd))
    big = np.abs(fd) > peak * 1e-2
    rel = np.abs(jac[big] / fd[big] - 1.0)
    assert np.nanmedian(rel) < 5e-2


# --- the EOS factor in norm -------------------------------------------------
from sigway.kernels import NORM_PRESETS  # noqa: E402

_RD = NORM_PRESETS["RD"]


def _b(w):
    return (1.0 - 3.0 * w) / (1.0 + 3.0 * w)


@pytest.mark.parametrize("w", [0.20, 0.28, 0.45, 0.60])
def test_norm_is_units_prefactor_times_power_law(w):
    """norm = units prefactor * (k/k_ref)^{-2b}, exactly."""
    k = np.geomspace(1e-3, 1e-1, 7)
    got = np.array(ConstantWKernel(K_REF).norm(k, w))
    assert np.allclose(got, _RD * (k / K_REF) ** (-2.0 * _b(w)),
                       rtol=0, atol=0)


def test_norm_tilt_is_unity_at_k_ref():
    for w in (0.20, 0.45, 0.60):
        got = np.array(ConstantWKernel(K_REF).norm(np.array([K_REF]), w))
        assert float(got[0]) == _RD


@pytest.mark.parametrize("spec", ["CT", 2.0])
def test_norm_argument_sets_units_only(spec):
    """`norm=` replaces the units prefactor; the EOS factor still applies."""
    w, k = 0.28, np.geomspace(1e-3, 1e-1, 5)
    base = NORM_PRESETS[spec] if isinstance(spec, str) else spec
    got = np.array(ConstantWKernel(K_REF, norm=spec).norm(k, w))
    assert np.allclose(got, base * (k / K_REF) ** (-2.0 * _b(w)),
                       rtol=0, atol=0)


def test_norm_method_override_replaces_everything():
    """Overriding the method, not the argument, drops the EOS factor."""

    class _NoTilt(ConstantWKernel):
        def norm(self, k, w):
            return Kernel.norm(self, k, w)

    k = np.geomspace(1e-3, 1e-1, 5)
    assert np.allclose(np.array(_NoTilt(K_REF).norm(k, 0.28)), _RD,
                       rtol=0, atol=0)


def test_k_ref_is_required():
    """No value of k_ref makes the factor vanish, so there is no safe default."""
    with pytest.raises(TypeError):
        ConstantWKernel()
