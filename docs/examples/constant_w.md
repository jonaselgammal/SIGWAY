# Constant equation of state

Scalar-induced GWs from a log-normal $\mathcal P_\zeta$ during an era with
constant $w$. The physics and conventions are on
[Thermal histories](../theory/thermal_histories.md#constant-equation-of-state).

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from sigway.spectrum import OmegaGW
from sigway.kernels import ConstantWKernel
from sigway.perturbations import AnalyticPerturbations


def pzeta_lognormal(k, logAs, logDelta, logks):
    As, Delta, ks = 10.0**logAs, 10.0**logDelta, 10.0**logks
    return As / (jnp.sqrt(2 * jnp.pi) * Delta) * jnp.exp(
        -0.5 / Delta**2 * jnp.log(k / ks) ** 2
    )


params = (-2.5, -0.30103, -2.0)
model = OmegaGW(
    AnalyticPerturbations(pzeta_lognormal, ("logAs", "logDelta", "logks")),
    ConstantWKernel(k_ref=10.0 ** params[2]),
)
model.parameter_names            # ('logAs', 'logDelta', 'logks', 'w')
```

`k_ref` is the scale of the $(k/k_{\rm ref})^{-2b}$ factor. Here it is the
peak of $\mathcal P_\zeta$, so the amplitude is the one at the peak; pass the
reheating scale $k_{\rm rh}$ instead for the physical amplitude.

## The spectrum

```python
f = jnp.geomspace(1e-5, 2e-2, 300)
for w in (0.15, 1 / 3, 0.7):
    omega = model(f, *params, w)
```

![Constant-w spectra](../assets/images/figures/constw_spectra_light.svg#only-light){ .example-fig }
![Constant-w spectra](../assets/images/figures/constw_spectra_dark.svg#only-dark){ .example-fig }

The resonance at $u+v = 1/c_s$ moves with $c_s = \sqrt w$: the resonant peak
sits near $k = 2 c_s k_*$, so it shifts to higher frequency as $w$ grows. At $w=1/3$
the result is the radiation-domination spectrum.

## Derivatives in $w$

The default `SimpsonIntegrator` splits the $t$ integral at
$t_{\rm res}(w) = 1/\sqrt w - 1$ and moves its nodes with it, so
$\Omega_{\rm GW}$ is smooth in $w$ and jax differentiates through it:

```python
f_one = jnp.array([1e-3])
w_grid = jnp.linspace(0.1, 0.9, 81)
omega_w = jax.vmap(lambda w: model(f_one, *params, w)[0])(w_grid)
domega_w = jax.vmap(jax.grad(lambda w: model(f_one, *params, w)[0]))(w_grid)
```

![d ln Omega / dw](../assets/images/figures/constw_dw_light.svg#only-light){ .example-fig }
![d ln Omega / dw](../assets/images/figures/constw_dw_dark.svg#only-dark){ .example-fig }

The derivative is continuous through $w = 1/3$ (grey line), where the kernel
changes from a step to an integrable divergence at $t_{\rm res}$. On a fixed
$t$ grid the same derivative is wrong by up to two orders of magnitude, since
$t_{\rm res}$ crosses grid nodes as $w$ changes. For Fisher forecasts
`model.jacobian(f, theta)` gives all columns at once.

---

:material-download: **[Download this example as a notebook](constant_w.ipynb)**
