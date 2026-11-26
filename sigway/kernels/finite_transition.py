r"""Finite-duration early-matter → radiation transition kernel.

Provides [FiniteTransitionKernel][sigway.kernels.FiniteTransitionKernel],
backed by the SIGWKernels C++ extension (``sigw_kernels``).
"""

import numpy as np
import jax.numpy as jnp

from sigway.constants import RD_SOUND_SPEED
from sigway.kernels.base import Kernel, get_u, get_v


class FiniteTransitionKernel(Kernel):
    """Finite early-matter-domination -> radiation transition kernel.

    Backed by the SIGWKernels C++ extension (``sigw_kernels``): the kernel
    value comes from solving the background, the scalar perturbations and the
    tensor Green's function, so it is **not** jit-able (runs on the eager
    integrator path) and **not** autodiff-able (gradients via finite
    differences). SIGWAY owns the (s, t) integral and P_zeta; this class returns
    only the per-node oscillation-averaged kernel I^2.

    The C++ core runs in dimensionless "tilde" units, but ``OmegaGW`` is called
    with the **physical GW frequency f in Hz** (the SIGWAY convention, via
    ``k = 2*pi*f``). The kernel converts internally to the dimensionless
    ``k_tilde`` using SIGWKernels's exact frequency map:
    ``k_tilde = k_phys * eta_R`` with ``k_phys = f / k_to_freq_Hz(1 Mpc^-1)``,
    i.e. ``k_tilde = k * eta_R / (2*pi * C_Hz)``. Free parameters:

    * ``beta_tilde`` -- transition sharpness (the sole shape parameter; the
      derived eta_Gamma/Gamma_max are handled inside the C++ calibration);
    * ``T_R`` -- reheating temperature [GeV] -> eta_R, the frequency-axis scale.

    The source cutoff is NOT a kernel parameter: it is the support of whatever
    P_zeta the user composes (e.g. a heaviside-cutoff spectrum), as in the
    instant-eMD case.
    """

    k_dependent = True
    jittable = False
    param_names = ("beta_tilde", "T_R")
    # the C++ kernel is opaque to jax -> every parameter uses finite differences
    nonsmooth_params = ("beta_tilde", "T_R")

    def __init__(
        self,
        present_day=True,
        transfer_rtol=1.0e-3,
        max_transfer_nodes=10000,
        bg_n_points=40000,
        verbose=False,
    ):
        # norm is parameter-dependent (see norm()); the base spec is unused.
        super().__init__(norm=1.0)
        try:
            import sigw_kernels as _pg
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "FiniteTransitionKernel requires the optional SIGWKernels "
                "extension 'sigw_kernels', which is not installed. See "
                "https://github.com/ayagh19/SIGWKernels for build "
                "instructions."
            ) from exc
        self._pg = _pg
        self.present_day = present_day
        # resolution knobs forwarded to compute_kernel_grid (mutable: set them
        # on the instance for a convergence study). Grid knobs (n_s, n_t_pole,
        # n_t_far) live on GaussLegendreIntegrator.
        self.transfer_rtol = transfer_rtol
        self.max_transfer_nodes = max_transfer_nodes
        self.bg_n_points = bg_n_points
        self.verbose = verbose
        # Hz per Mpc^-1 (k_to_freq_Hz is linear); used to map SIGWAY's
        # f [Hz] -> k_phys [Mpc^-1] -> k_tilde.
        self._C_Hz = float(self._pg.k_to_freq_Hz(1.0))
        self._cache = {}  # (beta_tilde, T_R) -> prepare_transition dict
        # H_f from the last compute_kernel_grid call (batch eta_f); norm() must
        # use it so (k_tilde/H_f)^2 * I^2 stays eta_f-gauge consistent.
        self._last_H_f = None

    def t_singular(self, beta_tilde, T_R):
        return (1.0 / RD_SOUND_SPEED - 1.0,)

    def _prepare(self, beta_tilde, T_R):
        """Cached scalars (eta_R, H_f, present_day_factor, gamma_R)."""
        key = (float(beta_tilde), float(T_R))
        if key not in self._cache:
            self._cache[key] = self._pg.prepare_transition(
                key[0], key[1], bg_n_points=self.bg_n_points
            )
        return self._cache[key]

    def _k_tilde(self, k, eta_R):
        """SIGWAY k = 2*pi*f [Hz] -> dimensionless k_tilde = k_phys * eta_R."""
        return jnp.asarray(k) * eta_R / (2.0 * jnp.pi * self._C_Hz)

    def overline_Isq(self, t, s, k, beta_tilde, T_R):
        pr = self._prepare(beta_tilde, T_R)
        u = get_u(t, s)
        v = get_v(t, s)
        kt = self._k_tilde(k, pr["eta_R"])  # k_tilde from f [Hz]
        shape = jnp.broadcast_shapes(jnp.shape(u), jnp.shape(kt))
        kt_b = jnp.broadcast_to(kt, shape)
        k1t = jnp.broadcast_to(u * kt, shape)
        k2t = jnp.broadcast_to(v * kt, shape)

        def _flat(x):
            # np.asarray(jax array) is read-only; the C++ binding needs a
            # writable, owning, C-contiguous float64 buffer -> force a copy.
            return np.array(np.asarray(x).ravel(), dtype=np.float64, copy=True)

        res = self._pg.compute_kernel_grid(
            float(beta_tilde),
            _flat(kt_b),
            _flat(k1t),
            _flat(k2t),
            gamma_R_tilde=pr["gamma_R_tilde"],
            transfer_rtol=self.transfer_rtol,
            max_transfer_nodes=self.max_transfer_nodes,
            bg_n_points=self.bg_n_points,
            verbose=self.verbose,
        )
        # H_f comes from the batch eta_f the kernel actually used; cache it for
        # norm(), which OmegaGW.__call__ invokes right after this.
        self._last_H_f = float(res["H_f"])
        return jnp.asarray(res["I2"]).reshape(shape)

    def norm(self, k, beta_tilde, T_R):
        """Omega_GW prefactor (1/12)(k_tilde/H_f)^2 [* present-day transfer].

        Uses H_f from the most recent overline_Isq (the batch eta_f), which
        OmegaGW.__call__ always evaluates before norm. Falls back to the
        prepare() estimate (eta_f = 100*etaR) if called standalone.
        """
        pr = self._prepare(beta_tilde, T_R)
        H_f = self._last_H_f if self._last_H_f is not None else pr["H_f"]
        kt = self._k_tilde(k, pr["eta_R"])
        base = (1.0 / 12.0) * (kt / H_f) ** 2
        if self.present_day:
            base = base * pr["present_day_factor"]
        return base
