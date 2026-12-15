"""Radiation-domination kernel physics.

These pin the closed-form oscillation-averaged transfer function used for every
RD spectrum. The reference is an *independent* numpy re-derivation of
\\overline{I^2}(u,v) from the literature (see _sigway_oracle.kernel_RD_text),
not a stored snapshot. Tolerances are ~1e-10: the two implementations agree to
~1e-11, so this bites on any real change to the kernel.

Targets stable physics (the kernel's numerical output), so it survives the
planned Kernel-class refactor; only the import line would move.
"""

import numpy as np
import jax.numpy as jnp
import pytest

from sigway.kernels import (
    I_sq_RD,
    I_sq_MD,
    I_sq_IRD_LV,
    I_sq_IRD_res,
    RadiationKernel,
    InstantEMDKernel,
    PureMDKernel,
)
from scipy.special import sici

from sigway.spectrum import OmegaGW
from sigway.integrators import GaussLegendreIntegrator
from _sigway_oracle import kernel_RD_text
import _sigway_configs as C

# (t, s) sample grid spanning sub- and super-resonance (t = sqrt(3)-1) regions.
_T = np.geomspace(1e-2, 1e2, 60)
_S = np.linspace(0.0, 0.97, 25)  # avoid s=1 boundary (v=0 -> 1/v^3 blow-up)
_TT, _SS = np.meshgrid(_T, _S, indexing="ij")


def test_rd_kernel_matches_textbook():
    """Production I_sq_RD (t,s form) == independent (u,v) literature
    re-derivation to ~1e-10 -- two different algebraic forms in two different
    libraries agreeing pins the kernel."""
    got = np.array(I_sq_RD(jnp.array(_TT), jnp.array(_SS), k=1.0))
    ref = kernel_RD_text(_TT, _SS)
    assert np.nanmax(np.abs(got / ref - 1.0)) < 1e-10


def test_radiation_kernel_class():
    """RadiationKernel wraps I_sq_RD, is k-independent, carries the RD norm."""
    kern = RadiationKernel()
    got = np.array(kern.overline_Isq(jnp.array(_TT), jnp.array(_SS), 1.0))
    ref = np.array(I_sq_RD(jnp.array(_TT), jnp.array(_SS), 1.0))
    assert np.array_equal(got, ref)
    assert kern.k_dependent is False
    assert kern.param_names == ()
    assert np.allclose(kern.t_singular(), (np.sqrt(3.0) - 1.0,))
    assert np.isclose(kern.norm(1.0), 0.39 * 4.2e-5 / 6.0, rtol=1e-12)


def test_instant_emd_kernel_class():
    """InstantEMDKernel wraps the LV + resonant cores and the eMD metadata."""
    kern = InstantEMDKernel()
    t = jnp.array([0.3, 1.0])
    s = jnp.array([0.2, 0.5])
    # only etaR is a kernel param; kmax is unused by the cores (dummy 0.0)
    assert np.array_equal(
        np.array(kern.overline_Isq(t, s, 0.02, 2000.0)),
        np.array(I_sq_IRD_LV(t, s, 0.02, 0.0, 2000.0)),
    )
    assert np.array_equal(
        np.array(kern.overline_Isq_resonance(t, s, 0.02, 2000.0)),
        np.array(I_sq_IRD_res(t, s, 0.02, 0.0, 2000.0)),
    )
    assert kern.k_dependent is True
    assert kern.param_names == ("etaR",)
    assert np.allclose(kern.t_singular(2000.0), (np.sqrt(3.0) - 1.0,))
    assert np.isclose(kern.norm(1.0), 1.0 / 6.0)  # bare/CT default


def test_instant_emd_matches_inomata():
    """Omega_GW of InstantEMDKernel for a flat source cut at kmax equals the
    closed forms of Inomata et al. 2019 (arXiv:1904.12879), Eqs. (B5) and
    (B7) with Y = 2.3: the large-scale part at k << kmax and the resonant
    part near the peak. In between (B5) uses a large-t approximation."""
    cfg = C.ANALYTIC_CONFIGS["emd_imd2rd"]
    As, kmax, etaR = cfg["params"]
    model = OmegaGW(
        C.perturbations_for("emd_imd2rd"),
        C.kernel_for("emd_imd2rd"),
        GaussLegendreIntegrator(k_max=lambda k, As, kmax, etaR: kmax),
    )
    kt = np.array([0.02, 0.05, 0.9, 1.0])  # k / kmax
    got = np.array(model(jnp.array(kt * kmax / (2 * np.pi)), As, kmax, etaR))

    xR, xm = kt * kmax * etaR, kmax * etaR
    si, ci = sici(xR / 2)
    poly = (
        5376
        - 17640 * kt
        + 23760 * kt**2
        - 16425 * kt**3
        + 5825 * kt**4
        - 847 * kt**5
    )
    ls = (4 * ci**2 + (np.pi - 2 * si) ** 2) / 86016000000 * xR**3 * xm**5
    s0 = np.clip(2 * xm / xR - np.sqrt(3), 0.0, 1.0)
    res = 2.3 * 2.30285 / 102400000 * np.sqrt(3) * xR**7
    res *= s0 * (15 - 10 * s0**2 + 3 * s0**4)
    ref = As**2 * (ls * poly + res)
    np.testing.assert_allclose(got, ref, rtol=1e-2)


def test_kernel_norm_override_and_error():
    """norm is overridable; an unknown preset raises a clear error."""
    assert np.isclose(RadiationKernel(norm="bare").norm(1.0), 1.0 / 6.0)
    assert np.isclose(RadiationKernel(norm=2.5).norm(1.0), 2.5)
    with pytest.raises(ValueError, match="Unknown norm preset"):
        RadiationKernel(norm="nope")


def test_pure_md_kernel_class():
    """PureMDKernel wraps the constant I_sq_MD = 18/25 core and its metadata."""
    kern = PureMDKernel()
    t = jnp.array([0.3, 1.0])
    s = jnp.array([0.2, 0.5])
    got = np.array(kern.overline_Isq(t, s, 1.0))
    assert np.array_equal(got, np.array(I_sq_MD(t, s, 1.0)))
    # core broadcasts the 18/25 constant to the shape of its (t, s) inputs
    assert got.shape == (2,)
    assert np.allclose(got, 18.0 / 25.0)
    assert kern.k_dependent is False
    assert kern.param_names == ()
    assert kern.t_singular() == ()
    assert kern.overline_Isq_resonance is None
    assert np.isclose(kern.norm(1.0), 1.0 / 6.0)  # CT default
