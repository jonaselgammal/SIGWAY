r"""Finite-duration early-matter → radiation transition kernel.

Provides [FiniteTransitionKernel][sigway.kernels.FiniteTransitionKernel],
backed by the SIGWKernels C++ extension (``sigw_kernels``).
"""

import numpy as np
import jax
import jax.numpy as jnp

from sigway.constants import RD_SOUND_SPEED
from sigway.kernels.base import Kernel


class FiniteTransitionKernel(Kernel):
    r"""Finite early-matter-domination → radiation transition kernel.

    The kernel value comes from the SIGWKernels C++ extension
    (``sigw_kernels``), which solves the background, the scalar perturbations
    and the tensor Green's function through a transition of finite duration.
    SIGWAY owns the $(s, t)$ integral and $\mathcal{P}_\zeta$; this class
    returns the kernel on the nodes it is given.

    The call goes to the host through ``jax.pure_callback``, so the kernel
    traces under ``jit`` but has no derivative: `OmegaGW.jacobian` takes every
    column by finite differences.

    ``OmegaGW`` is called with the GW frequency $f$ in Hz ($k = 2\pi f$). The
    C++ core works in tilde units, $\tilde k = k_\mathrm{phys}\,\eta_R$, with
    $k_\mathrm{phys} = f / $ ``k_to_freq_Hz(1 Mpc^-1)``. Free parameters:

    * ``beta_tilde``: transition sharpness;
    * ``T_R``: reheating temperature in GeV, which sets $\eta_R$ and so the
      frequency scale.

    The source cutoff is not a kernel parameter: it is the support of the
    $\mathcal{P}_\zeta$ you compose (use
    [GaussLegendreIntegrator][sigway.integrators.GaussLegendreIntegrator]
    with ``k_max`` for a sharp one).

    Parameters
    ----------
    present_day : bool
        Multiply by the transfer to today, giving $\Omega_{\rm GW} h^2$.
    transfer_rtol : float
        Tolerance of the scalar transfer table. The C++ code solves the
        scalar perturbations for a set of source momenta and interpolates
        between them; it bisects until a solve at each interval midpoint
        agrees with the interpolation to this relative error.
    max_transfer_nodes : int
        Upper bound on the number of momenta in that table. If refinement
        needs more, the call raises ``NumericalConvergenceError``; raise the
        bound rather than loosening ``transfer_rtol``.
    bg_n_points : int
        Number of points on which the background ($a$, $\mathcal H$) through
        the transition is solved and splined.
    verbose : bool
        Let the C++ core print its node counts.
    """

    k_dependent = True
    differentiable = False
    param_names = ("beta_tilde", "T_R")
    nonsmooth_params = ("beta_tilde", "T_R")

    def __init__(
        self,
        present_day=True,
        transfer_rtol=1.0e-3,
        max_transfer_nodes=10000,
        bg_n_points=40000,
        verbose=False,
    ):
        super().__init__(norm=1.0)
        try:
            import sigw_kernels
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "FiniteTransitionKernel requires the SIGWKernels extension "
                "'sigw_kernels'. See https://github.com/ayagh19/SIGWKernels "
                "for build instructions."
            ) from exc
        self._sk = sigw_kernels
        self.present_day = present_day
        self.transfer_rtol = transfer_rtol
        self.max_transfer_nodes = max_transfer_nodes
        self.bg_n_points = bg_n_points
        self.verbose = verbose
        # Hz per Mpc^-1; k_to_freq_Hz is linear
        self._C_Hz = float(self._sk.k_to_freq_Hz(1.0))
        self._prepared = {}

    def t_singular(self, beta_tilde, T_R):
        return (1.0 / RD_SOUND_SPEED - 1.0,)

    def _prepare(self, beta_tilde, T_R):
        """eta_R, present-day factor and gamma_R for these parameters."""
        key = (float(beta_tilde), float(T_R))
        if key not in self._prepared:
            self._prepared[key] = self._sk.prepare_transition(
                *key, bg_n_points=self.bg_n_points
            )
        return self._prepared[key]

    def _kernel_host(self, t, s, k, beta_tilde, T_R):
        r"""$\overline{I^2}\,(\tilde k / H_f)^2$ on the nodes, in numpy.

        $H_f$ is the conformal Hubble rate at the evaluation time the C++
        core picks for this batch; $(\tilde k/H_f)^2 \overline{I^2}$ does not
        depend on that choice, so the factor is applied here and `norm` is
        free of it.
        """
        pr = self._prepare(beta_tilde, T_R)
        shape = np.broadcast_shapes(t.shape, s.shape, k.shape)
        kt = np.broadcast_to(
            k * pr["eta_R"] / (2.0 * np.pi * self._C_Hz), shape
        )
        u = np.broadcast_to((t + s + 1.0) / 2.0, shape)
        v = np.broadcast_to((t - s + 1.0) / 2.0, shape)
        rows = np.stack([kt.ravel(), (u * kt).ravel(), (v * kt).ravel()], 1)
        # integrators pad with copies of real nodes; solve each triple once
        _, first, inverse = np.unique(
            np.ascontiguousarray(rows).view(np.dtype((np.void, 24))).ravel(),
            return_index=True,
            return_inverse=True,
        )
        kt_u, k1_u, k2_u = (np.array(c) for c in rows[first].T)
        res = self._sk.compute_kernel_grid(
            float(beta_tilde),
            kt_u,
            k1_u,
            k2_u,
            gamma_R_tilde=pr["gamma_R_tilde"],
            transfer_rtol=self.transfer_rtol,
            max_transfer_nodes=self.max_transfer_nodes,
            bg_n_points=self.bg_n_points,
            verbose=self.verbose,
        )
        out = np.asarray(res["I2"]) * (kt_u / float(res["H_f"])) ** 2
        return out[inverse].reshape(shape)

    def overline_Isq(self, t, s, k, beta_tilde, T_R):
        shape = jnp.broadcast_shapes(jnp.shape(t), jnp.shape(s), jnp.shape(k))
        return jax.pure_callback(
            self._kernel_host,
            jax.ShapeDtypeStruct(shape, jnp.float64),
            t,
            s,
            k,
            beta_tilde,
            T_R,
            vmap_method="sequential",
        )

    def norm(self, k, beta_tilde, T_R):
        r"""$1/6$, times the transfer to today if ``present_day``.

        The $(\tilde k / H_f)^2$ of the $\Omega_{\rm GW}$ prefactor is part of
        the kernel value, see `overline_Isq`.
        """
        if not self.present_day:
            return jnp.full(jnp.shape(k), 1.0 / 6.0)

        def factor(beta_tilde, T_R):
            pdf = self._prepare(beta_tilde, T_R)["present_day_factor"]
            return np.float64(pdf)

        pdf = jax.pure_callback(
            factor,
            jax.ShapeDtypeStruct((), jnp.float64),
            beta_tilde,
            T_R,
            vmap_method="sequential",
        )
        return (1.0 / 6.0) * pdf * jnp.ones(jnp.shape(k))
