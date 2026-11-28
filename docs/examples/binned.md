# Binned spectrum

`Binned_P_zeta` describes $\mathcal P_\zeta$ by constant amplitudes in
logarithmic bins (see [Scalar perturbations](../guide/perturbations.md#binned)).
Here a log-normal peak is projected onto 10, 20, 50 and 100 bins and the
resulting $\Omega_{\rm GW}$ is compared with the exact one. Like the
coefficient tables, the comparison is for radiation domination.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from sigway.spectrum import OmegaGW
from sigway.kernels import RadiationKernel
from sigway.perturbations import AnalyticPerturbations
from sigway.binned_pzeta import Binned_P_zeta


def pzeta_lognormal(k, logAs, logDelta, logks):
    As, Delta, ks = 10.0**logAs, 10.0**logDelta, 10.0**logks
    return As / (jnp.sqrt(2 * jnp.pi) * Delta) * jnp.exp(
        -0.5 / Delta**2 * jnp.log(k / ks) ** 2
    )


theta = (-2.0, jnp.log10(0.5), jnp.log10(2 * jnp.pi * 3e-3))   # peak at 3 mHz
f = jnp.geomspace(1e-4, 1e-1, 200)

exact = OmegaGW(
    AnalyticPerturbations(pzeta_lognormal, ("logAs", "logDelta", "logks")),
    RadiationKernel(norm="RD"),
)(f, *theta)
```

The bins are $[p_i, p_{i+1})$ with lower edges `fp`, in units of
$k = 2\pi f$. Each amplitude is the spectrum at the logarithmic centre of its
bin:

```python
binned = {}
for nbins in (10, 20, 50, 100):
    model = Binned_P_zeta("binned", "Binned", nbins=nbins)
    centres = model.fp * jnp.sqrt(model.fp[1] / model.fp[0])
    amps = jnp.log10(pzeta_lognormal(centres, *theta))
    binned[nbins] = model(f, *amps)
```

![Binned spectra](../assets/images/figures/binned_nbins_light.svg#only-light){ .example-fig }
![Binned spectra](../assets/images/figures/binned_nbins_dark.svg#only-dark){ .example-fig }

With 10 bins the peak, about one bin wide, is smeared out. From 50 bins on the
binned spectrum follows the exact one closely; with 100 bins it agrees at the
peak to 0.5%.

---

:material-download: **[Download this example as a notebook](binned.ipynb)**
