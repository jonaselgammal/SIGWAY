"""FiniteTransitionKernel + GaussLegendreIntegrator (SIGWKernels C++ backend).

These tests need the optional ``sigw_kernels`` extension; they skip cleanly
when it is not built. The reference is the monolithic C++ pipeline
``sigw_kernels.compute_spectrum`` (its own pole-aware Gauss-Legendre grid):
the SIGWAY composition (FiniteTransitionKernel returning only the kernel, SIGWAY
owning the (s,t) integral via GaussLegendreIntegrator and P_zeta) must reproduce
it.

Everything is done in tilde units with eta_R = 1 (T_R chosen so) so SIGWAY's
k = 2*pi*f equals the C++ k_tilde and the two can be compared directly.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

pg = pytest.importorskip("sigw_kernels")

from sigway.kernels import FiniteTransitionKernel  # noqa: E402
from sigway.perturbations import AnalyticPerturbations  # noqa: E402
from sigway.spectrum import OmegaGW  # noqa: E402
from sigway.integrators import GaussLegendreIntegrator  # noqa: E402

K_MAX_T = 450.0
A_S, N_S, K_PIV = 2.1e-9, 0.97, 5.82e-11
C_HZ = float(pg.k_to_freq_Hz(1.0))  # Hz per Mpc^-1 (k=2*pi*f -> k_tilde)


def _eta_R_unity():
    """T_R such that eta_R == 1."""
    return pg.T_R_to_eta_R(1.0)


def _pz_factory(eta_R):
    """Heaviside-cut power law; maps SIGWAY k = 2*pi*f [Hz] -> k_tilde."""

    def p_zeta(k, A_s):
        kt = jnp.asarray(k) * eta_R / (2.0 * jnp.pi * C_HZ)
        return jnp.where(kt <= K_MAX_T, A_s * (kt / K_PIV) ** (N_S - 1.0), 0.0)

    return p_zeta


def _build(beta, present_day=False, n_pts=20, T_R=None):
    # default: T_R so eta_R == 1 (lets us compare to compute_spectrum in tilde)
    T_R = _eta_R_unity() if T_R is None else T_R
    ker = FiniteTransitionKernel(present_day=present_day)
    eta_R = ker._prepare(beta, T_R)["eta_R"]
    k_tilde = np.geomspace(1.0, 800.0, n_pts)
    # physical f [Hz] whose kernel k_tilde reproduces this k_tilde grid
    f = k_tilde * C_HZ / eta_R
    pert = AnalyticPerturbations(_pz_factory(eta_R), ("A_s",))
    # cutoff in kvec = 2*pi*f units
    k_max_kvec = K_MAX_T * 2.0 * np.pi * C_HZ / eta_R
    integ = GaussLegendreIntegrator(k_max=k_max_kvec)
    model = OmegaGW(pert, ker, integrator=integ)
    return model, ker, T_R, k_tilde, jnp.asarray(f)


def test_gl_grid_matches_cpp():
    """GaussLegendreIntegrator's (s,t) grid is the C++ build_ts_grid, node
    for node, in every branch (pole far below, between, and above t_cap)."""
    ks = jnp.array([6.19, 237.28, 435.69, 700.0])
    integ = GaussLegendreIntegrator(k_max=K_MAX_T, n_s=5, n_near=40, n_far=20)
    (s, t, w, _), _ = integ.nodes(FiniteTransitionKernel(), ks, (), (1.0, 1.0))
    s, t, w = np.broadcast_arrays(*(np.asarray(a) for a in (s, t, w)))
    for j, k in enumerate(ks):
        g = pg._debug_ts_grid(
            float(k), k_max_tilde=K_MAX_T, n_s=5, n_t_pole=40, n_t_far=20
        )
        real = w[..., j] > 0
        ours = sorted(zip(t[..., j][real], s[..., j][real], w[..., j][real]))
        ref = sorted(zip(g["t"], g["s"], g["weights"]))
        np.testing.assert_allclose(ours, ref, rtol=1e-12, atol=1e-15)


# --- end-to-end accuracy vs the C++ pipeline --------------------------------
@pytest.mark.parametrize("beta", [1.0, 5.0])
def test_gl_matches_compute_spectrum(beta):
    """OmegaGW(FiniteTransitionKernel, GaussLegendre) == compute_spectrum (bulk).

    The Gauss-Legendre integrator reproduces the C++ source-era spectrum to
    ~1e-5 across the physically relevant range (within ~6 orders of the peak).
    The far tail (>~10 orders down) is allowed looser since the C++ adds an
    exact-tail refinement there that the clustered kernel cache does not.
    """
    model, ker, T_R, k_tilde, f = _build(beta)
    om = np.asarray(model(f, A_S, beta, T_R))
    ref = np.asarray(
        pg.compute_spectrum(
            beta,
            k_tilde,
            k_max_tilde=K_MAX_T,
            A_s=A_S,
            n_s=N_S,
            k_pivot_tilde=K_PIV,
        )["OmegaGW_etac"]
    )
    rel = np.abs(om / ref - 1.0)
    peak = ref.max()
    bulk = ref > peak * 1e-6
    assert np.nanmax(rel[bulk]) < 1e-3
    assert np.nanmedian(rel[bulk]) < 1e-4


def test_differentiable_in_params():
    """OmegaGW.jacobian (all finite differences for the opaque kernel).

    Uses a realistic T_R (1e7 GeV) so the central-difference step
    h = 1e-5 max(|theta|, 1) is a sensible relative perturbation (the eta_R=1
    convention elsewhere makes T_R ~ 1e-7, too small for the absolute floor).
    """
    beta, T_R = 5.0, 1.0e7
    model, ker, T_R, k_tilde, f = _build(beta, n_pts=5, T_R=T_R)
    jac = np.asarray(model.jacobian(f, jnp.array([A_S, beta, T_R])))
    assert np.all(np.isfinite(jac))
    # nonzero sensitivity to beta_tilde (column 1)
    assert np.nanmax(np.abs(jac[:, 1])) > 0.0


def test_frequencies_beyond_support():
    """Above 2 k_max the spectrum is zero, and asking for those frequencies
    does not change the C++ batch, so the in-band values are unchanged."""
    model, _, T_R, k_tilde, f = _build(100.0, n_pts=12)
    f_out = jnp.asarray(np.array([2.05, 3.0]) * K_MAX_T * C_HZ)
    inside = np.asarray(model(f, A_S, 100.0, T_R))
    both = np.asarray(model(jnp.concatenate([f, f_out]), A_S, 100.0, T_R))
    np.testing.assert_array_equal(both[-2:], 0.0)
    np.testing.assert_allclose(both[:-2], inside, rtol=1e-12)
