# Integration

The integrator evaluates the double integral over $(s,t)$. The three
integrators differ only in where they put the nodes; all of them run inside a
compiled model. How the nodes are placed is on the
[theory page](../theory/integration.md).

| integrator | nodes | use it for |
|---|---|---|
| `SimpsonIntegrator` | automatic, split at the kernel's singular points | the default |
| `GaussLegendreIntegrator` | automatic, exact domain of a source with a cutoff | sources with a sharp cutoff, `FiniteTransitionKernel` |
| `GridIntegrator` | your $s$ and $t$ grids | anything the automatic grids do not cover |

## Simpson

```python
from sigway.integrators import SimpsonIntegrator

SimpsonIntegrator(n_s=15, n_near=101, n_far=301, t_max=1e3, t_min=1e-5)
```

`n_s` nodes in $s$, `n_near` nodes on each side of every singular point of the
kernel, `n_far` nodes in the tail up to `t_max`. At output $k$ the integrand
reaches $t \approx 2k_{\rm src}/k$ for a source at $k_{\rm src}$, so `t_max`
must cover the lowest frequency you evaluate. It can be a callable
`t_max(k, *theta)` returning one value per $k$.

## Gauss-Legendre

```python
from sigway.integrators import GaussLegendreIntegrator

GaussLegendreIntegrator(k_max=kmax, n_s=5, n_near=40, n_far=20)
```

For a source that vanishes above $k_{\max}$ the integrand is zero beyond a
line in $(s,t)$. `GaussLegendreIntegrator(k_max=...)` integrates exactly up to
that line instead of cutting across it. `k_max` is in the units of $k=2\pi f$
and may be a callable `k_max(k, *theta)` when the cutoff is a parameter. For a
source without a cutoff pass `t_max` instead.

## Your own grids

`GridIntegrator(s, t)` runs Simpson on the grids you give. `t` may be an array
or a callable `t(k, *theta)` that returns one column per output $k$, so the
range can follow the source:

```python
from sigway.integrators import GridIntegrator

def t_adaptive(k, logAs, logDelta, logks):
    ks = 10.0**logks
    upper = jnp.exp(4 * 10.0**logDelta) * (2 * ks / k)
    lo = jnp.linspace(1e-5, 0.999, 200)[:, None] * jnp.ones_like(k)
    hi = jnp.geomspace(jnp.ones_like(k), upper, 600)
    return jnp.concatenate([lo, hi], axis=0)

integrator = GridIntegrator(jnp.linspace(0.0, 1.0, 10), t_adaptive)
```

Your grid is used as given. If the kernel is not smooth somewhere in $t$
(`kernel.t_singular(*params)` says where) and that point moves with a
parameter, put grid points there in the callable.

## Checking convergence

Compare against a run with more nodes at the parameters you care about:

```python
coarse = OmegaGW(perts, kernel, SimpsonIntegrator())
fine = OmegaGW(perts, kernel, SimpsonIntegrator(n_s=31, n_near=201, n_far=601))
rel = jnp.abs(coarse(f, *theta) / fine(f, *theta) - 1)
```

For a log-normal source of width $\Delta = 0.5$, the defaults agree with a
16 times finer grid to $10^{-3}$ for every shipped kernel; the test suite
checks this. A narrower peak in $\mathcal P_\zeta$ needs more nodes.
