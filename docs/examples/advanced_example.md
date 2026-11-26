# Components tour

`OmegaGW` composes **three swappable parts**:

- **perturbations** — the curvature spectrum $\mathcal{P}_\zeta(k)$;
- **kernel** — the transfer function for the source era;
- **integrator** — the numerical quadrature over the internal momenta $(s,t)$.

This page walks through the options for each, plus the shared inference interface.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from sigway.spectrum import OmegaGW
from sigway.kernels import RadiationKernel, InstantEMDKernel, ConstantWKernel
from sigway.integrators import (
    SimpsonIntegrator, GaussLegendreIntegrator, GridIntegrator,
)
from sigway.perturbations import AnalyticPerturbations
from sigway.single_field import SingleFieldPerturbations
from sigway.binned_pzeta import Binned_P_zeta
```

## 1. Perturbations — the spectrum $\mathcal{P}_\zeta(k)$

A `ScalarPerturbations` object evaluates $\mathcal{P}_\zeta(k,\theta)$ and carries its
parameter names. There are three ways to get one.

### (a) Analytic — a closed form

`AnalyticPerturbations(func, names)` wraps any callable `func(k, *params)`. If a parameter
sits **inside an integration limit** (e.g. a sharp cutoff $k_{\max}$), flag it with
`nonsmooth_params` so the Jacobian differentiates it by finite differences:

```python
src = AnalyticPerturbations(
    pzeta_flat_cutoff, ("As", "kmax"), nonsmooth_params=("kmax",)
)
```

### (b) Single-field inflation — solve Mukhanov–Sasaki

`SingleFieldPerturbations` integrates the background **and** the mode equations for a
potential $V(\phi)$ and returns $\mathcal{P}_\zeta$. The potential below has a
quasi-inflection point (ultra-slow-roll) tuned to stay CMB-consistent while enhancing
small-scale power.

```python
def usr_potential(phi, a, lam, v, nfac):
    b = (1 + nfac) * (1 - a**2/3 + a**2/3 * (9/(2*a**2) - 1)**(2/3))
    x = phi / v
    return lam * v**4/12 * x**2 * (6 - 4*a*x + 3*x**2) / (1 + b*x**2)**2

usr_pert = SingleFieldPerturbations(
    usr_potential, ("a", "lam", "v", "nfac"),
    phi0=3.0, N_CMB_to_end=58.0,
)
usr_params = (0.71224, 1.47312e-06, 0.19689, 1.86902e-05)

k = jnp.geomspace(1e-5, 10.0, 200)
pzeta = usr_pert(k, *usr_params)        # P_zeta array from the solver
```

![P_zeta from MS solver](../assets/images/figures/adv_pzeta_usr_light.svg#only-light){ .example-fig }
![P_zeta from MS solver](../assets/images/figures/adv_pzeta_usr_dark.svg#only-dark){ .example-fig }

### (c) Binned — model-independent

`Binned_P_zeta` represents $\mathcal{P}_\zeta$ as free log-amplitudes in $k$-bins — fit or
forecast the spectrum without committing to a template. It is itself a full model
(precomputed coefficients, no $(s,t)$ integral) but exposes the **same** interface.

```python
binned = Binned_P_zeta("binned", "Binned", nbins=100)
binned.parameter_names              # ('A_0', 'A_1', ..., 'A_99')

amps = [-4.0] * len(binned.parameter_names)   # log10 bin amplitudes
amps[50] = 0.0                                # excite one bin
f_b = jnp.geomspace(2e-5, 1.0, 80)
omega_binned = binned(f_b, *amps)
```

![Binned spectrum](../assets/images/figures/adv_binned_light.svg#only-light){ .example-fig }
![Binned spectrum](../assets/images/figures/adv_binned_dark.svg#only-dark){ .example-fig }

## 2. Kernels — the source era

Swapping the kernel changes the cosmology:

- **`RadiationKernel`** — radiation domination; $k$-independent (the
  [simple example](simple_example.md)).
- **`ConstantWKernel`** — an era with constant equation of state $w$; contributes the
  parameter `w` ([example](constant_w.md)).
- **`InstantEMDKernel`** — an **early matter-dominated** era ending in a sudden transition
  to radiation; $k$-dependent and contributing one parameter, the transition time `etaR`.
- **`FiniteTransitionKernel`** — the same with a transition of finite duration, computed
  by the SIGWKernels C++ extension ([example](finite_transition.md)).

What each assumes is on [Thermal histories](../theory/thermal_histories.md). Here the
source is flat with a sharp cutoff at `kmax`, so the integrand stops on a line in $(s,t)$;
`GaussLegendreIntegrator(k_max=...)` integrates exactly that domain. `k_max` may be a
callable of the parameters:

```python
def pzeta_flat_cutoff(k, As, kmax):
    return jnp.heaviside(kmax - k, 1.0) * As

emd_source = AnalyticPerturbations(
    pzeta_flat_cutoff, ("As", "kmax"), nonsmooth_params=("kmax",)
)
emd_model = OmegaGW(
    emd_source, InstantEMDKernel(),
    GaussLegendreIntegrator(k_max=lambda k, As, kmax, etaR: kmax),
)
emd_model.parameter_names               # ('As', 'kmax', 'etaR')

f_emd = jnp.geomspace(2.1e-9, 5e-2, 350)
omega_emd = emd_model(f_emd, As=2.1e-9, kmax=0.06, etaR=2000.0)
```

![Induced GWs from eMD](../assets/images/figures/adv_emd_light.svg#only-light){ .example-fig }
![Induced GWs from eMD](../assets/images/figures/adv_emd_dark.svg#only-dark){ .example-fig }

## 3. Integrators — the $(s,t)$ quadrature

The integrator owns the numerical method; all three share one weighted sum and trace under
`jit`.

- **`SimpsonIntegrator(n_s, n_near, n_far, t_max)`**, the default. It places its own nodes:
  every kernel declares where it is not smooth in $t$ (`kernel.t_singular`, e.g. the
  resonance at $t=\sqrt3-1$), and the integrator splits there and clusters its nodes
  toward each point. When that point moves with a parameter (constant $w$), the nodes move
  with it, so the spectrum stays smooth and differentiable.
- **`GaussLegendreIntegrator(k_max, n_s, n_near, n_far)`** does the same with
  Gauss-Legendre nodes and integrates the exact domain of a source with a cutoff, as in
  the eMD example above.
- **`GridIntegrator(s, t)`** uses grids you supply, for convergence studies or integrands
  whose features the integrator cannot know about. `t` may be a callable `t(k, *theta)` so
  its range follows the source:

```python
def pzeta_lognormal(k, logAs, logDelta, logks):
    As, Delta, ks = 10.0**logAs, 10.0**logDelta, 10.0**logks
    return As / (jnp.sqrt(2 * jnp.pi) * Delta) * jnp.exp(
        -0.5 / Delta**2 * jnp.log(k / ks) ** 2
    )

def t_adaptive(k, logAs, logDelta, logks):
    ks = 10.0**logks
    upper = jnp.exp(4 * 10.0**logDelta) * (2 * ks / k)
    lo = jnp.linspace(1e-5, 0.999, 200)[:, None] * jnp.ones_like(k)
    hi = jnp.geomspace(jnp.ones_like(k), upper, 600)
    return jnp.concatenate([lo, hi], axis=0)

custom = OmegaGW(
    AnalyticPerturbations(pzeta_lognormal, ("logAs", "logDelta", "logks")),
    RadiationKernel(),
    GridIntegrator(jnp.linspace(0.0, 1.0, 10), t_adaptive),
)
```

A grid of your own is not split at the kernel's singular points; if one moves with a
parameter, build the grid around `kernel.t_singular(...)` in the callable. To use a
different scheme entirely, subclass `Integrator` and implement `nodes`.

## 4. The shared inference interface

Every model — analytic, single-field or binned — exposes one ordered parameter vector and an
autodiff Jacobian $\partial\Omega_{\mathrm{GW}}/\partial\theta$, the building block of a
Fisher forecast (forward-mode autodiff, with finite differences for `nonsmooth_params`).

```python
f = jnp.geomspace(1e-5, 1e-1, 200)
theta = [-2.5, -0.30103, -2.0]
jac = model.jacobian(f, theta)      # shape (len(f), n_params)
```

![Parameter sensitivities](../assets/images/figures/adv_sensitivity_light.svg#only-light){ .example-fig }
![Parameter sensitivities](../assets/images/figures/adv_sensitivity_dark.svg#only-dark){ .example-fig }

The curves are $\partial \ln \Omega_{\mathrm{GW}}/\partial\theta$ — the dimensionless
response of the spectrum to each parameter.

---

:material-download: **[Download this example as a notebook](advanced_example.ipynb)** —
the runnable version, including the plotting code.
