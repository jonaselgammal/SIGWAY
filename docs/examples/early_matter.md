# Gradual reheating

Scalar-induced GWs from an early matter era that ends in a transition of
finite duration, with `FiniteTransitionKernel`. The kernel needs the
SIGWKernels extension (see [Installation](../getting-started/installation.md));
the physics is on
[Thermal histories](../theory/thermal_histories.md#early-matter-domination-with-gradual-reheating).

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import sigw_kernels

from sigway.spectrum import OmegaGW
from sigway.kernels import FiniteTransitionKernel
from sigway.integrators import GaussLegendreIntegrator
from sigway.perturbations import AnalyticPerturbations
```

## Units

The C++ core works in tilde units, $\tilde k = k\,\eta_R$, with $\eta_R$ set by
the reheating temperature. SIGWAY's $k$ is $2\pi f$ with $f$ in Hz; the kernel
converts. A source written in tilde units needs the same conversion:

```python
T_R = 1e2                      # GeV
k_max_t, k_piv_t = 450.0, 5.82e-11
eta_R = sigw_kernels.T_R_to_eta_R(T_R)
C_Hz = sigw_kernels.k_to_freq_Hz(1.0)      # Hz per Mpc^-1


def pzeta_cut(k, A_s):
    kt = k * eta_R / (2.0 * jnp.pi * C_Hz)
    return jnp.where(kt <= k_max_t, A_s * (kt / k_piv_t) ** (-0.03), 0.0)
```

## The model

The source stops at $\tilde k_{\max}$, so the integrand stops on a line in
$(s,t)$. `GaussLegendreIntegrator(k_max=...)` integrates exactly that domain,
with nodes clustered at the sound-horizon resonance; `k_max` is in the units
of SIGWAY's $k$.

```python
model = OmegaGW(
    AnalyticPerturbations(pzeta_cut, ("A_s",)),
    FiniteTransitionKernel(transfer_rtol=3e-4),
    GaussLegendreIntegrator(
        k_max=k_max_t * 2.0 * jnp.pi * C_Hz / eta_R, n_near=30, n_far=10
    ),
)
model.parameter_names          # ('A_s', 'beta_tilde', 'T_R')

f = jnp.geomspace(1e-5, 0.999 * 2 * k_max_t * C_Hz / eta_R, 120)
omega = {beta: model(f, 2.1e-9, beta, T_R) for beta in (100.0, 500.0)}
```

![Gradual reheating](../assets/images/figures/finite_transition_light.svg#only-light){ .example-fig }
![Gradual reheating](../assets/images/figures/finite_transition_dark.svg#only-dark){ .example-fig }

Each call is one C++ solve, made from inside the compiled integral through
`jax.pure_callback`; everything else in the integral is negligible next to
it. The spectrum vanishes above twice the source cutoff, $\tilde k =
2\tilde k_{\max}$.

The kernel has no jax derivative, so `model.jacobian` takes every column by
finite differences. The resolution knobs are `transfer_rtol`,
`max_transfer_nodes` and `bg_n_points` on the kernel and the node counts on
the integrator; check convergence in both before quoting a result.

The full pipeline, including a comparison with SIGWKernels's own
`compute_spectrum`, is `examples/finite_transition_pipeline.ipynb` in the
repository.
