# SIGWAY

![SIGWAY](assets/images/lockup_horizontal.svg#only-light){ .sigway-hero }
![SIGWAY](assets/images/lockup_horizontal_dark.svg#only-dark){ .sigway-hero }

**SIGWAY** (**S**calar-**I**nduced **G**ravitational **W**ave **A**nal**Y**sis) computes the
stochastic gravitational-wave background induced **at second order** by primordial
curvature perturbations — *scalar-induced gravitational waves* (SIGWs). It is under
active development by the LISA Cosmology Working Group; if you use it, please cite
[arXiv:2501.11320](https://arxiv.org/abs/2501.11320).

You build a spectrum from three interchangeable pieces, composed into one model:

```mermaid
flowchart LR
  P["𝒫<sub>ζ</sub>(k)<br/>primordial spectrum"] --> G(["OmegaGW"])
  K["kernel<br/>source era"] --> G
  I["integrator<br/>(s, t) quadrature"] --> G
  G --> O["Ω<sub>GW</sub>(f)"]
```

The whole pipeline is written in [JAX](https://jax.readthedocs.io): every model is
`jit`-compiled and **differentiable**, so a Fisher forecast is one `.jacobian` call away.

## What it can do

- **Analytic power spectra.** Hand `AnalyticPerturbations` any closed-form
  $\mathcal{P}_\zeta(k)$ — a log-normal peak, broken power law, flat-with-cutoff,
  oscillatory multifield template, … — and get $\Omega_{\mathrm{GW}}(f)$. Cheap and
  fully differentiable.
- **Inflation from first principles.** `SingleFieldPerturbations` is a
  Mukhanov–Sasaki solver: give it an inflaton potential $V(\phi)$ and it
  integrates the background **and** the mode equations to produce
  $\mathcal{P}_\zeta$ — e.g. ultra-slow-roll quasi-inflection-point models.
- **Binned / model-independent reconstruction.** `BinnedOmegaGW` represents
  $\mathcal{P}_\zeta$ as free amplitudes in $k$-bins — a template-free way to fit or
  forecast the spectrum, exposing the same `parameter_names` / `jacobian` interface as
  everything else.
- **Different thermal histories.** Switch the source era by swapping the kernel:
  radiation domination, a constant equation of state $w$, or an early matter-dominated
  era ending in a sudden or a gradual transition to radiation. See
  [Thermal histories](guide/thermal_histories.md).
- **Built for inference.** Models are `jit`-compiled and differentiable: one ordered
  parameter vector plus a `.jacobian` (forward-mode autodiff, with finite differences
  for non-smooth knobs such as a source cutoff) gives Fisher forecasts directly. The
  integrators split the $(s,t)$ integral at the kernel's singular points and move their
  nodes with them, so derivatives stay right when a resonance moves with a parameter.
- **Composable & extensible.** `OmegaGW` simply composes a *perturbations* object, a
  *kernel* and an *integrator* — each a small base class you can subclass to add new
  physics or a new quadrature.

## Where to start

- **[Installation](getting-started/installation.md)**, then the
  **[Quickstart](getting-started/quickstart.md)**: a spectrum in a few lines.
- **[Guide](guide/model.md)**: how to use each part of a model.
- **[Examples](examples/constant_w.md)**: worked cases for other thermal histories.
- **[Theory](theory/index.md)**: the equations behind each part.
- **[About](about/citing.md)**: how to cite SIGWAY, who develops it, and the
  changelog.
