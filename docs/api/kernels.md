# sigway.kernels

Thermal histories. The equations are on
[Theory: thermal histories](../theory/thermal_histories.md), usage in the
[guide](../guide/thermal_histories.md), and the kernel protocol in
[Writing your own components](../guide/extending.md#a-kernel).

## Kernel classes

### Base class

::: sigway.kernels.Kernel
    options:
      heading_level: 4

### Radiation domination

::: sigway.kernels.RadiationKernel
    options:
      heading_level: 4

### Constant equation of state

::: sigway.kernels.ConstantWKernel
    options:
      heading_level: 4

### Early matter domination, sudden reheating

::: sigway.kernels.InstantEMDKernel
    options:
      heading_level: 4

### Early matter domination, gradual reheating

::: sigway.kernels.FiniteTransitionKernel
    options:
      heading_level: 4

#### Accuracy of FiniteTransitionKernel

The accuracy of a model with this kernel is set in two places, the C++ solve
and the integrator:

| setting | default | controls | change it |
|---|---|---|---|
| `transfer_rtol` | `1e-3` | error of the interpolated scalar transfer | rarely |
| `max_transfer_nodes` | `10000` | size limit of the transfer table | if the call raises `NumericalConvergenceError` |
| `bg_n_points` | `40000` | resolution of the background | rarely |
| `n_near` (integrator) | `40` | $t$ nodes on each side of the resonance | first |

For the model of the
[example](../examples/early_matter.md#gradual-reheating) (a flat source cut at
$\tilde k_{\max} = 450$, $T_R = 100$ GeV) we measured:

- Changing `transfer_rtol` between `1e-2` and `1.25e-4` or `bg_n_points`
  between `1000` and `80000` moves $\Omega_{\rm GW}$ by less than
  $4\times10^{-5}$ of its peak at $\tilde\beta = 10$ and less than $10^{-7}$
  at $\tilde\beta = 100$ and $1000$. The transfer table needs about 470
  nodes.
- `n_near` = 40, 80 and 120 differ from `n_near=240` by about $10^{-2}$,
  $4\times10^{-3}$ and $2\times10^{-3}$ of the peak at $\tilde\beta = 100$
  and $1000$, and by somewhat less at $\tilde\beta = 10$. `n_s` and `n_far`
  make no difference.

To reach a given precision, double `n_near` until the spectrum changes by
less than you need, then check the kernel the same way by halving
`transfer_rtol` and doubling `bg_n_points`. The
[example](../examples/early_matter.md#accuracy) shows the check.

### Pure matter domination (reference)

::: sigway.kernels.PureMDKernel
    options:
      heading_level: 4

## Helper functions

These are used internally by the kernels and the integrator; most users never call them
directly.

### Internal-momentum geometry

The change of variables $u=(t+s+1)/2$, $v=(t-s+1)/2$ and the geometric factor.

::: sigway.kernels.get_u
    options:
      heading_level: 4
::: sigway.kernels.get_v
    options:
      heading_level: 4
::: sigway.kernels.polynomial
    options:
      heading_level: 4

### Normalisation

Resolve a norm specification (preset name, constant, or callable) into the
$\Omega_{\rm GW}$ prefactor applied by each kernel.

::: sigway.kernels.resolve_norm_preset
    options:
      heading_level: 4

### Kernel cores (per era)

The closed-form transfer functions each kernel evaluates.

::: sigway.kernels.I_sq_RD
    options:
      heading_level: 4
::: sigway.kernels.I_sq_MD
    options:
      heading_level: 4
::: sigway.kernels.I_sq_IRD_LV
    options:
      heading_level: 4
::: sigway.kernels.I_sq_IRD_res
    options:
      heading_level: 4
::: sigway.kernels.I_sq_w
    options:
      heading_level: 4
