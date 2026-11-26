"""SIGWAY `FiniteTransitionKernel` as an SGWBinner `Template_Omega_gw`.

This is the glue between the two stacks:

* **SIGWAY** owns the physics — `OmegaGW(perturbations, kernel, integrator)` with
  `FiniteTransitionKernel` (the finite-duration eMD -> RD transition, backed by the
  SIGWKernels C++ extension).
* **SGWBinner** (`sgwb_common`) owns the LISA machinery — the Fisher code in
  `~/Documents/DDPC` drives everything through the `Template_Omega_gw`
  interface (`template`, `d1`, `parameterNames`).

Parameters (all log10, which is what keeps the Fisher matrix well conditioned):

======================  ====================================================
``log_A_s``             primordial amplitude at the CMB pivot k=0.05/Mpc
``log_beta``            transition sharpness ``beta_tilde``; large = fast
                        transition (-> instantaneous limit), small = slow
``log_T_R``             reheating temperature [GeV]; sets the frequency scale
======================  ====================================================

``n_s`` and the source cutoff ``k_max_tilde`` are held fixed (see the module
constants / constructor) — ``n_s`` is near-degenerate with ``log_A_s`` over the
narrow band LISA sees, and ``k_max_tilde`` is near-degenerate with ``log_T_R``
(both translate the spectrum in frequency).

Two things make this affordable. Each `OmegaGW` call is one C++ solve (~10 s for
the ~400 in-band points of the standard Fisher grid), so

1. **the spectrum is evaluated only where it is nonzero.** `P_zeta` has compact
   support (heaviside cut at ``k_max_tilde``), so Omega_GW vanishes *exactly*
   above ``2 * k_max_tilde``; those frequencies are filled with zeros instead of
   being solved. Verified against direct evaluation — it is exact, not an
   approximation.
2. **evaluations are cached** on ``(freq_id, params)``, because the Fisher code
   asks for the same template repeatedly (SNR, then derivatives, then plots).

Derivatives use central differences in the *log* parameters (`d1` overrides the
base class, whose adaptive `scipy.differentiate.derivative` would call the C++
solver many more times than the 2-per-parameter this needs).
"""

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import sigw_kernels as pg
from sigway.kernels import FiniteTransitionKernel
from sigway.perturbations import AnalyticPerturbations
from sigway.spectrum import OmegaGW
from sigway.integrators import GaussLegendreIntegrator

from sgwb_common.template_class import Template_Omega_gw

# Hz per Mpc^-1. k_to_freq_Hz is linear, so one call fixes the constant.
C_HZ = float(pg.k_to_freq_Hz(1.0))
# CMB pivot [Mpc^-1] -- the scale A_s is defined at.
K_PIVOT_MPC = 0.05


class FiniteTransitionTemplate(Template_Omega_gw):
    """Omega_GW h^2 today for a finite-duration eMD -> RD transition.

    Parameters
    ----------
    n_s : float
        Scalar tilt of P_zeta, held fixed.
    k_max_tilde : float
        Source cutoff in tilde units (k_max * eta_R), held fixed. Omega_GW is
        exactly zero above ``2 * k_max_tilde``.
    dstep : float or sequence
        Central-difference step, *absolute* in the log10 parameters (so 0.01
        means 1% in ln-space, i.e. ~2.3% in the parameter itself).
    kernel_kwargs : dict
        Resolution knobs forwarded to `FiniteTransitionKernel`. The defaults here
        match the tightened settings in SIGWAY's `finite_transition_pipeline.ipynb`
        (``transfer_rtol=3e-4``), not the looser library defaults.
    integrator_kwargs : dict
        Grid knobs forwarded to `GaussLegendreIntegrator`.
    """

    def __init__(
        self,
        n_s=0.97,
        k_max_tilde=450.0,
        dstep=0.01,
        kernel_kwargs=None,
        integrator_kwargs=None,
        verbose=False,
        **kwargs,
    ):
        self._model = "finite_transition_sigway"
        self._model_label = "SIGW (gradual eMD$\\to$RD)"
        self.parameterNames = {
            "log_A_s": r"$\log_{10} A_s$",
            "log_beta": r"$\log_{10} \tilde{\beta}$",
            "log_T_R": r"$\log_{10} (T_R/\mathrm{GeV})$",
        }
        self.parameterLabels = list(self.parameterNames.values())

        self.n_s = float(n_s)
        self.k_max_tilde = float(k_max_tilde)
        self.dstep = dstep
        self.verbose = verbose

        kk = dict(
            present_day=True,
            transfer_rtol=3e-4,
            max_transfer_nodes=5_000_000,
            bg_n_points=40000,
            verbose=False,
        )
        kk.update(kernel_kwargs or {})
        self._kernel = FiniteTransitionKernel(**kk)

        ik = dict(n_s=5, n_t_pole=30, n_t_far=10)
        ik.update(integrator_kwargs or {})
        self._integrator_kwargs = ik

        self.template = self.__template
        self.d1 = self.__dtemplate
        self.d2 = self.d2template  # base class; unused by the Fisher code

        self._cache = {}
        self.n_solves = 0  # how many C++ solves this template has done

    # ------------------------------------------------------------------ #
    #  Derived scales
    # ------------------------------------------------------------------ #

    def eta_R(self, log_T_R):
        """Conformal time at reheating [Mpc] for T_R = 10**log_T_R GeV."""
        return float(pg.T_R_to_eta_R(10.0**log_T_R))

    def f_cut(self, log_T_R):
        """Highest frequency [Hz] with nonzero Omega_GW: k_tilde = 2*k_max."""
        return 2.0 * self.k_max_tilde * C_HZ / self.eta_R(log_T_R)

    def f_of_k_tilde(self, k_tilde, log_T_R):
        return np.asarray(k_tilde) * C_HZ / self.eta_R(log_T_R)

    # ------------------------------------------------------------------ #
    #  The model
    # ------------------------------------------------------------------ #

    def _build_model(self, f, log_T_R):
        """Compose OmegaGW at this T_R (eta_R rescales P_zeta and the cutoff)."""
        eta_R = self.eta_R(log_T_R)
        k_piv_t = K_PIVOT_MPC * eta_R  # pivot in tilde units
        k_max_t = self.k_max_tilde
        n_s = self.n_s

        def p_zeta(k, A_s):
            # SIGWAY passes k = 2*pi*f [Hz]; convert to k_tilde.
            kt = k * eta_R / (2.0 * np.pi * C_HZ)
            return jnp.where(
                kt <= k_max_t, A_s * (kt / k_piv_t) ** (n_s - 1.0), 0.0
            )

        perturbations = AnalyticPerturbations(p_zeta, ("A_s",))
        integrator = GaussLegendreIntegrator(
            k_max=k_max_t * 2.0 * np.pi * C_HZ / eta_R,
            **self._integrator_kwargs,
        )
        return OmegaGW(
            perturbations, self._kernel, integrator=integrator,
            f=jnp.asarray(f),
        )

    def __template(self, f_vec, log_A_s, log_beta, log_T_R):
        f_vec = np.atleast_1d(np.asarray(f_vec, dtype=float))
        key = (hash(np.ascontiguousarray(f_vec).tobytes()),
               round(float(log_A_s), 12), round(float(log_beta), 12),
               round(float(log_T_R), 12))
        if key in self._cache:
            return self._cache[key]

        out = np.zeros_like(f_vec)
        band = f_vec <= self.f_cut(log_T_R)
        if band.any():
            model = self._build_model(f_vec[band], log_T_R)
            out[band] = np.asarray(
                model(
                    jnp.asarray(f_vec[band]),
                    10.0**log_A_s,
                    10.0**log_beta,
                    10.0**log_T_R,
                )
            )
            self.n_solves += 1
            if self.verbose:
                print(
                    f"    [template] solve #{self.n_solves}: "
                    f"{band.sum()} pts, log_A_s={log_A_s:.4f} "
                    f"log_beta={log_beta:.4f} log_T_R={log_T_R:.4f} "
                    f"-> peak {out.max():.3e}"
                )
        # Omega_GW cannot be negative; guard against C++ round-off at the edges.
        out = np.clip(out, 0.0, None)
        self._cache[key] = out
        return out

    def __dtemplate(self, index, f_vec, *theta, dstep=None):
        """Central difference in the log parameter `index`.

        Overrides the base class: its `scipy.differentiate.derivative` is
        adaptive and would call the (expensive) C++ solver many more times.
        """
        if index >= len(theta):
            raise IndexError(
                f"parameter index {index} out of range for "
                f"{len(theta)} parameters"
            )
        step = self.dstep if dstep is None else dstep
        if hasattr(step, "__len__"):
            step = step[index]
        step = float(step)

        up = list(theta)
        lo = list(theta)
        up[index] += step
        lo[index] -= step
        return (
            self.__template(f_vec, *up) - self.__template(f_vec, *lo)
        ) / (2.0 * step)

    # ------------------------------------------------------------------ #
    #  Diagnostics
    # ------------------------------------------------------------------ #

    def interior_zeros(self, f_vec, theta):
        """Indices where the kernel returns 0 *below* the cutoff.

        Omega_GW is legitimately zero above ``2*k_max``, but a zero strictly
        inside the support with positive neighbours is a solver failure, not
        physics. One such point is known: at k_tilde ~ 593 (beta=282, T_R=100
        GeV) `compute_kernel_grid` returns identically zero while the spectrum
        either side is smooth to 0.02% in frequency. It appears in the region
        k_tilde > 2*k_max/sqrt(3), where the t = sqrt(3)-1 resonance falls
        outside the cutoff integration domain.

        These are reported, never patched — silently interpolating over a
        solver failure is how a benchmark starts lying.
        """
        f_vec = np.atleast_1d(np.asarray(f_vec, dtype=float))
        om = self.__template(f_vec, *theta)
        inside = f_vec < self.f_cut(theta[-1])
        bad = np.where(inside & (om <= 0))[0]
        # only count those with a positive neighbour on each side
        return np.array([
            i for i in bad
            if 0 < i < len(om) - 1 and om[i - 1] > 0 and om[i + 1] > 0
        ], dtype=int)

    def check_amplitude_derivative(self, f_vec, theta, rtol=1e-3):
        """Self-test: Omega_GW is bilinear in P_zeta, so d ln Om/d log A_s = 2.

        Returns the measured value; the Fisher run asserts it against 2.0.
        This is an *independent* check on the finite-difference step, since the
        exact answer is known analytically.
        """
        om = self.__template(f_vec, *theta)
        dom = self.__dtemplate(0, f_vec, *theta)
        m = om > om.max() * 1e-3
        ratio = (dom[m] / om[m]) / np.log(10.0)
        return float(np.median(ratio))
