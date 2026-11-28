# Thermal histories

The kernel carries the expansion history during which the GWs are induced.
Swapping it changes the cosmology; everything else in the model stays the
same. What each kernel computes is on the
[theory page](../theory/thermal_histories.md).

| kernel | history | parameters | default norm |
|---|---|---|---|
| `RadiationKernel()` | radiation domination | none | `'RD'` |
| `ConstantWKernel(k_ref)` | constant equation of state $w$ | `w` | `'RD'` |
| `InstantEMDKernel()` | early matter domination, sudden reheating | `etaR` | `'CT'` |
| `FiniteTransitionKernel()` | early matter domination, gradual reheating | `beta_tilde`, `T_R` | today's $h^2$ |
| `PureMDKernel()` | matter domination throughout (reference only) | none | `'CT'` |

The kernel parameters are appended to the perturbation parameters in
`model.parameter_names`.

## Normalisation

Every kernel takes `norm=`:

- `'RD'`: $\Omega_{\rm GW}h^2$ today for GWs induced in radiation
  domination, $c_g\,\Omega_{r,0}h^2/6$;
- `'CT'` (or `'bare'`): $1/6$, the energy fraction at the time the kernel
  refers to;
- a float, or a callable `norm(k)`.

`ConstantWKernel` multiplies whatever `norm` gives by $(k/k_{\rm ref})^{-2b}$.
`FiniteTransitionKernel` computes the transfer to today itself; pass
`present_day=False` for the bare $1/6$.

## Radiation domination

```python
from sigway.kernels import RadiationKernel

kernel = RadiationKernel()
```

## Constant equation of state

```python
from sigway.kernels import ConstantWKernel

kernel = ConstantWKernel(k_ref=1e-2)        # adds the parameter 'w'
```

`k_ref` is the scale of the factor $(k/k_{\rm ref})^{-2b}$. With
$k_{\rm ref}=k_{\rm rh}$, the comoving Hubble scale at the end of the era, the
$\mathcal P_\zeta$ amplitude is the physical one. Any other choice rescales
the amplitude by $(k_{\rm rh}/k_{\rm ref})^{b}$; in a fit, fix `k_ref` to a
scale inside the band. `w` must lie in $(0, 1)$. Worked example:
[Constant equation of state](../examples/constant_w.md).

## Early matter domination, sudden reheating

`InstantEMDKernel` adds the transition time `etaR`, in the inverse units of
$k = 2\pi f$. The kernel is meant for a spectrum with a sharp cutoff
$k_{\max}$; use `GaussLegendreIntegrator(k_max=...)`, which integrates the
exact domain of such a source (see [Integration](integration.md)):

```python
import jax.numpy as jnp
from sigway.spectrum import OmegaGW
from sigway.kernels import InstantEMDKernel
from sigway.integrators import GaussLegendreIntegrator
from sigway.perturbations import AnalyticPerturbations

def pzeta_flat_cutoff(k, As, kmax):
    return jnp.heaviside(kmax - k, 1.0) * As

model = OmegaGW(
    AnalyticPerturbations(pzeta_flat_cutoff, ("As", "kmax"),
                          nonsmooth_params=("kmax",)),
    InstantEMDKernel(),
    GaussLegendreIntegrator(k_max=lambda k, As, kmax, etaR: kmax),
)
model.parameter_names               # ('As', 'kmax', 'etaR')
```

## Early matter domination, gradual reheating

`FiniteTransitionKernel` needs the SIGWKernels extension (see
[Installation](../getting-started/installation.md#the-finite-transition-kernel)).
Its parameters are the transition sharpness `beta_tilde` and the reheating
temperature `T_R` in GeV.

- It works in units of the transition time; a source written in those units
  needs converting, see
  [Early matter domination](../examples/early_matter.md#units).
- Each model call is one C++ solve. It runs inside a compiled model through
  `jax.pure_callback`, but jax cannot differentiate it, so `model.jacobian`
  takes every column by finite differences.
- Accuracy is set by `transfer_rtol`, `max_transfer_nodes` and `bg_n_points`
  on the kernel and by the node counts of the integrator. Check convergence in
  both before quoting a result. What each setting does and how to choose it
  is in the [API reference](../api/kernels.md#accuracy-of-finitetransitionkernel);
  the [example](../examples/early_matter.md#accuracy) walks through the check.

## Pure matter domination

`PureMDKernel` is the constant $\overline{I^2}=18/25$ of a universe that never
leaves matter domination. It is not a physical history and is kept for
cross-checks.
