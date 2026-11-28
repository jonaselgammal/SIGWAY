# Early matter domination

Scalar-induced GWs from an early matter-dominated era that ends in reheating,
with a sudden transition (`InstantEMDKernel`) and with a transition of finite
duration (`FiniteTransitionKernel`). The physics is on
[Thermal histories](../theory/thermal_histories.md#early-matter-domination).

In both cases the scalar spectrum is cut at $k_{\max}$, the smallest scale
that enters the horizon during the matter era, so the integrand stops on a
line in $(s,t)$. `GaussLegendreIntegrator(k_max=...)` integrates exactly that
domain.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from sigway.spectrum import OmegaGW
from sigway.kernels import InstantEMDKernel, FiniteTransitionKernel
from sigway.integrators import GaussLegendreIntegrator
from sigway.perturbations import AnalyticPerturbations
```

## Sudden reheating

`InstantEMDKernel` has one parameter, the transition time `etaR`, in the
inverse units of $k = 2\pi f$. Here the cutoff is a parameter too, so `k_max`
is a callable of the parameters and `kmax` takes its jacobian column by finite
differences.

```python
def pzeta_flat_cutoff(k, As, kmax):
    return jnp.heaviside(kmax - k, 1.0) * As

sudden = OmegaGW(
    AnalyticPerturbations(pzeta_flat_cutoff, ("As", "kmax"),
                          nonsmooth_params=("kmax",)),
    InstantEMDKernel(),
    GaussLegendreIntegrator(k_max=lambda k, As, kmax, etaR: kmax),
)

f = jnp.geomspace(2.1e-9, 5e-2, 350)
omega = sudden(f, As=2.1e-9, kmax=0.06, etaR=2000.0)
```

![Sudden reheating](../assets/images/figures/adv_emd_light.svg#only-light){ .example-fig }
![Sudden reheating](../assets/images/figures/adv_emd_dark.svg#only-dark){ .example-fig }

The spectrum vanishes above $2k_{\max}$. The sharp peak below it is the
resonance after the transition, the delta-function term of the kernel.

## Gradual reheating

`FiniteTransitionKernel` needs the SIGWKernels extension (see
[Installation](../getting-started/installation.md#the-finite-transition-kernel)).
Its parameters are the sharpness of the transition `beta_tilde` and the
reheating temperature `T_R` in GeV.

### Units

The C++ core works in tilde units, $\tilde k = k\,\eta_R$, with $\eta_R$ set by
the reheating temperature. SIGWAY's $k$ is $2\pi f$ with $f$ in Hz; the kernel
converts. A source written in tilde units needs the same conversion:

```python
import sigw_kernels

T_R = 1e2                      # GeV
k_max_t, k_piv_t = 450.0, 5.82e-11
eta_R = sigw_kernels.T_R_to_eta_R(T_R)
C_Hz = sigw_kernels.k_to_freq_Hz(1.0)      # Hz per Mpc^-1


def pzeta_cut(k, A_s):
    kt = k * eta_R / (2.0 * jnp.pi * C_Hz)
    return jnp.where(kt <= k_max_t, A_s * (kt / k_piv_t) ** (-0.03), 0.0)
```

### The model

`k_max` is in the units of SIGWAY's $k$.

```python
k_max = k_max_t * 2.0 * jnp.pi * C_Hz / eta_R

model = OmegaGW(
    AnalyticPerturbations(pzeta_cut, ("A_s",)),
    FiniteTransitionKernel(),
    GaussLegendreIntegrator(k_max=k_max),
)
model.parameter_names          # ('A_s', 'beta_tilde', 'T_R')

f = jnp.geomspace(1e-5, 0.999 * 2 * k_max_t * C_Hz / eta_R, 120)
omega = {beta: model(f, 2.1e-9, beta, T_R) for beta in (100.0, 500.0)}
```

![Gradual reheating](../assets/images/figures/finite_transition_light.svg#only-light){ .example-fig }
![Gradual reheating](../assets/images/figures/finite_transition_dark.svg#only-dark){ .example-fig }

A faster transition (larger $\tilde\beta$) gives a larger enhancement. Each
call is one C++ solve, which dominates the cost.

### Accuracy

Two things set the accuracy: the settings of the C++ kernel and the number of
integration nodes on either side of the resonance, `n_near`. Tighten one at a
time and compare:

```python
def spectrum(kernel, n_near=40):
    model = OmegaGW(
        AnalyticPerturbations(pzeta_cut, ("A_s",)),
        kernel,
        GaussLegendreIntegrator(k_max=k_max, n_near=n_near),
    )
    return model(f, 2.1e-9, 100.0, T_R)


def change(omega, reference):
    return float(jnp.max(jnp.abs(omega - reference)) / reference.max())


base = spectrum(FiniteTransitionKernel())

tight = spectrum(FiniteTransitionKernel(transfer_rtol=2.5e-4, bg_n_points=80000))
print(change(tight, base))      # 8e-09

finer = spectrum(FiniteTransitionKernel(), n_near=80)
finest = spectrum(FiniteTransitionKernel(), n_near=160)
print(change(base, finer))      # 1.1e-02
print(change(finer, finest))    # 4.1e-03
```

The kernel settings are converged far beyond the integrator, so `n_near` is
the setting to increase: here the default is good to about 1% of the peak and
`n_near=80` to about 0.4%. What each setting does is in the
[API reference](../api/kernels.md#accuracy-of-finitetransitionkernel).

The full pipeline, including a comparison with SIGWKernels's own
`compute_spectrum`, is `examples/finite_transition_pipeline.ipynb` in the
repository.

---

:material-download: **[Download this example as a notebook](early_matter.ipynb)**
