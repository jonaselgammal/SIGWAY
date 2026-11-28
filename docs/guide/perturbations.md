# Scalar perturbations

The perturbations object returns $\mathcal P_\zeta(k)$ for a parameter vector
and carries the parameter names. There are three ways to get one. The
equations are on the [theory page](../theory/perturbations.md).

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
```

## Analytic

`AnalyticPerturbations(func, names)` wraps any `func(k, *params)` written in
`jax.numpy`:

```python
from sigway.perturbations import AnalyticPerturbations

def pzeta_lognormal(k, logAs, logDelta, logks):
    As, Delta, ks = 10.0**logAs, 10.0**logDelta, 10.0**logks
    return As / (jnp.sqrt(2 * jnp.pi) * Delta) * jnp.exp(
        -0.5 / Delta**2 * jnp.log(k / ks) ** 2
    )

perts = AnalyticPerturbations(pzeta_lognormal, ("logAs", "logDelta", "logks"))
```

A parameter that enters a step, such as a sharp cutoff, has no useful
automatic derivative. List it in `nonsmooth_params` and the jacobian takes
that column by finite differences:

```python
def pzeta_flat_cutoff(k, As, kmax):
    return jnp.heaviside(kmax - k, 1.0) * As

perts_cut = AnalyticPerturbations(
    pzeta_flat_cutoff, ("As", "kmax"), nonsmooth_params=("kmax",)
)
```

## Single-field inflation

`SingleFieldPerturbations` solves the background and the Mukhanov-Sasaki
equation for a potential $V(\phi)$ and returns $\mathcal P_\zeta$. The
potential below has a quasi-inflection point that enhances small-scale power
while staying consistent with the CMB.

```python
from sigway.single_field import SingleFieldPerturbations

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
pzeta = usr_pert(k, *usr_params)
```

![P_zeta from MS solver](../assets/images/figures/adv_pzeta_usr_light.svg#only-light){ .example-fig }
![P_zeta from MS solver](../assets/images/figures/adv_pzeta_usr_dark.svg#only-dark){ .example-fig }

The solver runs outside jax (`jittable = False`): a model with it is not
compiled, and `model.jacobian` is not available. Solver settings and the
consistency checks it runs are in the
[API reference](../api/single_field.md).

## Binned

`Binned_P_zeta` represents $\mathcal P_\zeta$ by free $\log_{10}$ amplitudes in
logarithmic $k$ bins. $\Omega_{\rm GW}$ is then a quadratic form in the
amplitudes with precomputed coefficients, so there is no kernel and no $(s,t)$
integral at call time. The coefficients are computed with the
radiation-domination kernel, so the binned model only describes GWs induced
during radiation domination. It is a complete model with the same interface
as `OmegaGW`:

```python
from sigway.binned_pzeta import Binned_P_zeta

binned = Binned_P_zeta("binned", "Binned", nbins=100)
binned.parameter_names              # ('A_0', 'A_1', ..., 'A_99')

amps = [-4.0] * len(binned.parameter_names)
amps[50] = 0.0
omega_binned = binned(jnp.geomspace(2e-5, 1.0, 80), *amps)
```

Coefficient tables ship for 10, 15, 20, 30, 40, 50, 100 and 200 bins;
`path_to_C` loads a table of your own. How the number of bins affects a
spectrum is shown in the [binned example](../examples/binned.md).
