# How a model is built

A SIGWAY model is an [`OmegaGW`][sigway.spectrum.OmegaGW] built from three
parts:

```mermaid
flowchart LR
  P["𝒫<sub>ζ</sub>(k)<br/>primordial spectrum"] --> G(["OmegaGW"])
  K["kernel<br/>source era"] --> G
  I["integrator<br/>(s, t) quadrature"] --> G
  G --> O["Ω<sub>GW</sub>(f)"]
```

```python
from sigway.spectrum import OmegaGW

model = OmegaGW(perturbations, kernel, integrator)
omega = model(f, *theta)
```

<div class="parts-table" markdown>

| part | what it is | guide | theory |
|---|---|---|---|
| `perturbations` | $\mathcal P_\zeta(k)$ and its parameters | [Scalar perturbations](perturbations.md) | [Scalar perturbations](../theory/perturbations.md) |
| `kernel` | $\overline{I^2}$ and the normalisation, set by the expansion history | [Thermal histories](thermal_histories.md) | [Thermal histories](../theory/thermal_histories.md) |
| `integrator` | the quadrature over $(s,t)$; optional, `SimpsonIntegrator()` by default | [Integration](integration.md) | [Integration](../theory/integration.md) |

</div>

The binned model `BinnedOmegaGW` is the one exception: it is a complete model
on its own, with the same call interface (see
[Scalar perturbations](perturbations.md#binned)).

## Parameters

`model.parameter_names` lists every free parameter, the perturbation
parameters first and then the kernel parameters. Names must be unique across
the two. Pass the values positionally in that order or by keyword:

```python
model.parameter_names              # ('logAs', 'logDelta', 'logks', 'w')
model(f, -2.5, -0.3, -2.0, 0.5)
model(f, logAs=-2.5, logDelta=-0.3, logks=-2.0, w=0.5)
```

## Units

- `f` is the frequency in Hz. The perturbations and the kernel receive
  $k = 2\pi f$, so a $\mathcal P_\zeta(k)$ written for SIGWAY takes $k$ in
  $\mathrm{s}^{-1}$, and a kernel parameter with dimensions of time (the
  transition time `etaR` of `InstantEMDKernel`) is in seconds.
- `FiniteTransitionKernel` takes the reheating temperature `T_R` in GeV and
  works internally in units of the transition time, $\tilde k = k\eta_R$; see
  [Early matter domination](../examples/early_matter.md#units).
- The output is $\Omega_{\rm GW}$ in the normalisation of the kernel: today's
  $\Omega_{\rm GW}h^2$ for the `'RD'` preset, the energy fraction at the time
  the kernel refers to for `'CT'`. See
  [Thermal histories](thermal_histories.md#normalisation).

## Precision

The integrand spans many decades. Enable double precision before building a
model:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

## Evaluating on a fixed grid

The cost of a call scales with the number of frequencies. If you evaluate the
same model at many different frequency arrays, integrate once on a fixed grid
and interpolate:

```python
model = OmegaGW(perturbations, kernel,
                interp_grid=jnp.geomspace(1e-5, 1e-1, 100), interp="loglog")
```

`"loglog"` interpolates $\log\Omega_{\rm GW}$ in $\log f$; `"linear"` (the
default) interpolates $\Omega_{\rm GW}$ in $f$. For most spectra `"loglog"` is
the better choice, since $\Omega_{\rm GW}$ spans many decades and is close to
a power law between grid points.
