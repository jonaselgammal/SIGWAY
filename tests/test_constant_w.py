"""Constant equation-of-state kernel (ConstantWKernel).

The kernel evaluates the associated-Legendre transfer function through a
precomputed Chebyshev interpolant (sigway.special). These tests pin the two
properties that matter:

1. *correctness of the approximation*: the Chebyshev kernel reproduces the
   kernel assembled from the exact hypergeometric series (legendre_series,
   exact to ~1e-15 per point) -- so the speed trick did not cost accuracy where
   the integrand has weight;
2. *the physical limit*: at w = 1/3 (b = 0) the kernel and the resulting
   Omega_GW(f) reduce to the radiation-domination kernel / model;
3. *below the table floor*: the closed-form expansion that replaces the table
   near the branch points y = +-1 agrees with the Legendre functions
   (mpmath), gives the infrared slope 3 - 2|b| and the radiation spectrum far
   below the peak.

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
    Kernel,
    I_sq_w,
    I_sq_RD,
    get_u,
    get_v,
)
from sigway.special import (  # noqa: E402
    gamma_jax,
    G_cheby,
    G_core_mean,
    PplusP_jax,
    QplusQ_jax,
    QLplusQL_jax,
)
from sigway.spectrum import OmegaGW  # noqa: E402
from sigway.integrators import GridIntegrator, SimpsonIntegrator  # noqa: E402
from sigway.kernels import RadiationKernel  # noqa: E402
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
        integrator=GridIntegrator(jnp.array(cfg["s"]), t),
        interp_grid=jnp.array(cfg["f"]) if f is None else f,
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
    assert np.allclose(got, _RD * (k / K_REF) ** (-2.0 * _b(w)), rtol=0, atol=0)


@pytest.mark.parametrize("spec", ["CT", 2.0])
def test_norm_argument_sets_units_only(spec):
    """`norm=` replaces the units prefactor; the EOS factor still applies."""
    w, k = 0.28, np.geomspace(1e-3, 1e-1, 5)
    base = NORM_PRESETS[spec] if isinstance(spec, str) else spec
    got = np.array(ConstantWKernel(K_REF, norm=spec).norm(k, w))
    assert np.allclose(
        got, base * (k / K_REF) ** (-2.0 * _b(w)), rtol=0, atol=0
    )


def test_norm_method_override_replaces_everything():
    """Overriding the method, not the argument, drops the EOS factor."""

    class _NoTilt(ConstantWKernel):
        def norm(self, k, w):
            return Kernel.norm(self, k, w)

    k = np.geomspace(1e-3, 1e-1, 5)
    assert np.allclose(
        np.array(_NoTilt(K_REF).norm(k, 0.28)), _RD, rtol=0, atol=0
    )


# --- the table against the Legendre functions -------------------------------
# G(b, y) from mpmath at 50 digits (hypergeometric functions evaluated by
# mpmath, not by the series the table is built from). Rows are w, columns the
# y of _G_Y: around y = 0, where G has a zero at w = 1/3, across the seam of
# the two |y| < 1 blocks at 0.5, up to the floor, and beyond the resonance.
_G_Y = [0.0, 0.001, 0.03, 0.2, 0.499, 0.501, 0.9, 0.999, 0.9998]
_G_Y += [-1.0002, -1.01, -2.0, -50.0]
_G_MPMATH = {
    0.05: [
        1.279023359050e-01,
        1.279031354736e-01,
        1.286218005215e-01,
        1.595899824563e-01,
        3.145622037989e-01,
        3.159496927298e-01,
        5.848985489226e-01,
        4.873796483986e-01,
        4.774527651754e-01,
        4.638549023305e-01,
        3.704441846581e-01,
        2.708165707650e-02,
        3.605282074137e-05,
    ],
    0.17: [
        9.086823000288e-02,
        9.087027168745e-02,
        9.270601252842e-02,
        1.730740693897e-01,
        6.230316471911e-01,
        6.275321531931e-01,
        2.213743870699e00,
        4.080583694347e00,
        4.364518022764e00,
        3.896290243882e00,
        2.066508276325e00,
        7.394170268956e-02,
        9.229540958685e-05,
    ],
    0.34: [
        2.269862903417e-04,
        2.306941917927e-04,
        3.565530243054e-03,
        1.514582827873e-01,
        1.057829210203e00,
        1.067664916908e00,
        6.423962369278e00,
        4.045185791119e01,
        6.188720753383e01,
        5.211985669397e01,
        1.107684628989e01,
        1.444486134103e-01,
        1.645378592413e-04,
    ],
    0.45: [
        7.680225999769e-02,
        7.680693221899e-02,
        8.100960398370e-02,
        2.684772274820e-01,
        1.465074316129e00,
        1.478519616541e00,
        1.035651647865e01,
        1.294974412553e02,
        2.572235790410e02,
        2.204883630637e02,
        2.530952920817e01,
        1.836213519820e-01,
        1.972549505901e-04,
    ],
    0.6: [
        4.220254123834e-01,
        4.220313972034e-01,
        4.274154727512e-01,
        6.690402897277e-01,
        2.277728480319e00,
        2.296447293580e00,
        1.737065774123e01,
        4.717563991604e02,
        1.291274406612e03,
        1.147702103090e03,
        6.293821250227e01,
        2.279644430714e-01,
        2.263889551353e-04,
    ],
    0.8: [
        1.289974091540e00,
        1.289982013400e00,
        1.297109584957e00,
        1.618799124241e00,
        3.846675310281e00,
        3.873435416504e00,
        2.985152828921e01,
        1.803901871813e03,
        6.957445968910e03,
        6.412813817641e03,
        1.617556035713e02,
        2.749802094854e-01,
        2.466522526623e-04,
    ],
    0.95: [
        2.200302462925e00,
        2.200312049460e00,
        2.208937953665e00,
        2.599415662950e00,
        5.360434638081e00,
        5.394147857021e00,
        4.160111005906e01,
        4.016154032386e03,
        1.895245951395e04,
        1.777620725038e04,
        2.848294167461e02,
        3.044014344596e-01,
        2.535871103961e-04,
    ],
}


@pytest.mark.parametrize("w", list(_G_MPMATH))
def test_table_matches_legendre_functions(w):
    """G_cheby against mpmath over the whole range of y, for both signs.

    1e-5 for |y| < 1 and 1e-4 beyond the resonance. A single fit of log G
    over |y| < 1 fails this by up to 15% near y = 0.
    """
    b = (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
    y = np.array(_G_Y)
    ref = np.array(_G_MPMATH[w])
    tol = np.where(np.abs(y) < 1.0, 1e-5, 1e-4)
    for sign in (1.0, -1.0):
        ys = np.where(np.abs(y) < 1.0, sign * y, y)
        got = np.array(G_cheby(jnp.asarray(b), jnp.asarray(ys)))
        assert np.all(np.abs(got / ref - 1.0) < tol)


# --- below the table floor --------------------------------------------------
# (1/D) int_0^D G dd at D = 1e-5 from the Legendre functions themselves:
# mpmath at 90 digits, hypergeometric functions evaluated by mpmath, the
# integral by quadrature in log d down to 1e-60 plus a power-law remainder.
# Keys are (b, |y| < 1).
_CORE_MEAN_MPMATH = {
    (-0.45, True): 1808255.96961593,
    (-0.45, False): 1802276.99218846,
    (-0.25, True): 8698.29550694185,
    (-0.25, False): 8412.90448339657,
    (0.0, True): 124.421010732946,
    (0.0, False): 115.425868824386,
    (0.3, True): 5.63978670115584,
    (0.3, False): 5.45437756952359,
}


@pytest.mark.parametrize("key", list(_CORE_MEAN_MPMATH))
def test_core_mean_matches_legendre_functions(key):
    """The closed-form integral across the resonance, on both sides of it.

    The expansion is exact up to O(D), so 1e-4 at D = 1e-5. b = -0.45 is
    w = 0.88, where 1/(1+2b) = 10; b = 0 is radiation, where the two
    coefficients of the expansion have cancelling poles.
    """
    b, inner = key
    got = float(G_core_mean(b, 1e-5, inner))
    assert abs(got / _CORE_MEAN_MPMATH[key] - 1.0) < 1e-4


def _infrared_model(kernel):
    """Log-normal source, integrated far enough in t for f << f_peak."""

    def t_max(k, logAs, logDelta, logks, *kparams):
        return jnp.exp(5.0 * 10.0**logDelta) * 2.0 * 10.0**logks / k

    return OmegaGW(
        C.perturbations_for("lognormal_rd"),
        kernel,
        SimpsonIntegrator(21, 201, 1201, t_max=t_max),
    )


#: the log-normal of the "lognormal_rd" config peaks at about 1.6 mHz
_F_PEAK = 1.6e-3


def test_w_third_matches_radiation_far_below_the_peak():
    """ConstantW(w=1/3) == Radiation from the peak down to 1e-4 f_peak.

    Far below the peak the integrand lives at large t, where y -> 1 and the
    kernel leaves the Chebyshev table for the expansion.
    """
    cfg = C.ANALYTIC_CONFIGS["lognormal_rd"]
    f = _F_PEAK * jnp.geomspace(1e-4, 1.0, 13)
    o_w = np.array(
        _infrared_model(ConstantWKernel(K_REF))(f, *cfg["params"], 1.0 / 3.0)
    )
    o_rd = np.array(_infrared_model(RadiationKernel())(f, *cfg["params"]))
    assert np.max(np.abs(o_w / o_rd - 1.0)) < 2e-4


@pytest.mark.parametrize("w", [0.1, 0.6, 0.8])
def test_infrared_slope(w):
    """Omega_GW ~ f^(3 - 2|b|) far below the peak.

    k_ref is far from the peak so the (k/k_ref)^(-2b) factor is part of the
    measured slope, as in the scaling law.
    """
    cfg = C.ANALYTIC_CONFIGS["lognormal_rd"]
    f = _F_PEAK * jnp.array([1e-4, 3e-4])
    o = np.array(_infrared_model(ConstantWKernel(K_REF))(f, *cfg["params"], w))
    slope = np.log(o[1] / o[0]) / np.log(3.0)
    assert abs(slope - (3.0 - 2.0 * abs(_b(w)))) < 0.02
