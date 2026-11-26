# sigway.integrators

The integrator performs the double integral over the two internal momenta $s\in[0,1]$ and
$t\in[0,\infty)$. All three share one weighted sum and differ only in where they put the
nodes; all of them trace under `jit`.

| integrator | nodes | use it for |
|---|---|---|
| `SimpsonIntegrator` | automatic, split at the kernel's singular points | the default |
| `GaussLegendreIntegrator` | automatic, exact domain of a source with a cutoff | sharp cutoffs, the finite-transition kernel |
| `GridIntegrator` | your own $s$ and $t$ grids | convergence studies, special integrands |

To add a scheme, subclass `Integrator` and implement `nodes`.

## Base class

::: sigway.integrators.Integrator
    options:
      heading_level: 3

## Simpson on an automatic grid

::: sigway.integrators.SimpsonIntegrator
    options:
      heading_level: 3

## Gauss-Legendre

::: sigway.integrators.GaussLegendreIntegrator
    options:
      heading_level: 3

## Simpson on your grid

::: sigway.integrators.GridIntegrator
    options:
      heading_level: 3

## Simpson weights

::: sigway.integrators.simpson_weights_uniform
    options:
      heading_level: 3
::: sigway.integrators.simpson_weights_nonuniform
    options:
      heading_level: 3
