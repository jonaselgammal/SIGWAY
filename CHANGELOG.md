# Changelog

## 2.0.0 (2026-12-15)

This release breaks the 1.x API. The changes and how to update are below.

### New

- `ConstantWKernel`: GWs induced during an era with constant equation of
  state $w$, with the $(k/k_{\rm ref})^{-2b}$ factor in its norm. The
  Legendre-function kernel is evaluated through a Chebyshev interpolant
  (`sigway.special`), fast, jittable and smooth in $w$.
- `FiniteTransitionKernel`: early matter domination ending in a transition
  of finite duration, computed by the
  [SIGWKernels](https://github.com/ayagh19/SIGWKernels) C++ extension and
  called through `jax.pure_callback`, so the model traces under `jit`.
- `GaussLegendreIntegrator`: Gauss-Legendre quadrature on the exact domain
  of a source with a sharp cutoff, clustered at the kernel's singular points.
  For one singular point the grid is SIGWKernels's own `build_ts_grid`.
- `SimpsonIntegrator` now places its own nodes: it splits the $t$ integral at
  the kernel's singular points and clusters its nodes toward them. When a
  singular point moves with a parameter (constant $w$), the nodes move with
  it and the spectrum stays smooth and differentiable.
- Kernels declare where they are not smooth in $t$ with
  `t_singular(*params)`, which may depend on the parameters, and a
  resonance term with `overline_Isq_resonance`.
- A kernel can leave a core around a singular point to itself: `t_core`
  gives its half-width and `overline_Isq_resonance` the integral over it.
  `ConstantWKernel` does this at its resonance, where the kernel diverges
  like $|t-t_{\rm res}|^{2b}$ for $w>1/3$, using a closed-form expansion of
  the Legendre functions (`sigway.special.G_core_mean`). The Chebyshev table
  stops at a distance $10^{-4}$ from the resonance and was held constant
  inside, which made $\Omega_{\rm GW}$ too small by 0.1% at $w=1/3$, 4% at
  $w=0.6$ and 45% at $w=0.9$. `SimpsonIntegrator` and
  `GaussLegendreIntegrator` use the core; `GridIntegrator` does not.
- `ConstantWKernel` is also continued below the table floor at large $t$,
  which fixes its infrared tail below about $f_{\rm peak}/100$ (it was 24%
  low at $3\times10^{-3} f_{\rm peak}$ for $w=1/3$ and had the wrong slope
  for $w\neq1/3$).
- The Chebyshev table of `ConstantWKernel` is regenerated. For $|y|<1/2$ it
  now fits $G$ in $(b, y^2)$, not $\log G$: $G$ vanishes at $w=1/3$,
  $y=0$, and the single $\log G$ fit was off by up to 15% for $|y|<0.03$
  at other $w$. That changed $\Omega_{\rm GW}$ by up to $6\times10^{-4}$ of
  its peak ($w=0.17$ and $0.6$). The table now agrees with the Legendre
  functions to $10^{-6}$ for $|y|<1$.
- Documentation in five parts: Getting started, a Guide, Examples (constant
  $w$, early matter domination, the binned spectrum), Theory with the
  equations of each kernel, and the API reference.
- From the public 1.0.x line: `sigway.kernels` is a package with one module
  per era, physical constants live in `sigway.constants`, and
  `OmegaGW(..., interp_grid=..., interp="linear"|"loglog")` integrates on a
  coarse grid and interpolates.

### Changed

- Package layout: `sigway.integrators` and `sigway.perturbations` are
  packages like `sigway.kernels`. The Mukhanov-Sasaki solver lives in
  `sigway.perturbations.inflation` and is imported from
  `sigway.perturbations`. Imports from `sigway.integrators` are unchanged.
- The binned model is `sigway.binned.BinnedOmegaGW(nbins=50, norm="RD",
  path_to_C=None)`. The `model_name`, `model_label` and `backend` arguments,
  the `template`, `dtemplate_default` and `d1` methods and the
  `parameterNames`, `parameterLabels`, `knum` and `pnum` attributes are gone;
  use `__call__`, `jacobian`, `parameter_names` and `nbins`. The bin edges
  are `edges` (was `fp`), the table grid `k_table` (was `fk`).
- `BinnedOmegaGW` takes the kernels' `norm` presets (`'RD'`, `'CT'`,
  `'bare'`), so a number or callable `norm` means the same as for a kernel;
  `C_mij` is 6 times the 1.x table to match. Outside the table range the
  model returns $10^{-30}\,\mathcal N$.

- `OmegaGW(perturbations, kernel, integrator=None, ...)`: the `s=` and `t=`
  arguments are gone. Without an integrator the default is
  `SimpsonIntegrator()`. The 1.x behaviour on your own grids is
  `GridIntegrator(s, t)`, identical to round-off.
- `GaussLegendreIntegrator` takes its clustering points from the kernel;
  `t_pole` is gone, `n_t_pole` / `n_t_far` are `n_near` / `n_far`. It now
  adds the resonance term of `InstantEMDKernel`, which it used to drop,
  and is written in jax (jittable, differentiable in `k_max`).
- Normalisation follows the paper: `polynomial(t, s)` is the geometric
  factor $\mathcal G$ without the former factor 2, and the norm presets are
  $1/6$ (`'CT'`, `'bare'`) and $c_g\,\Omega_{r,0}h^2/6$ (`'RD'`). Spectra are
  unchanged.
- `Kernel.resonant_t` and `overline_Isq_resonant` are replaced by
  `t_singular` and `overline_Isq_resonance`; `Kernel.jittable` by
  `Kernel.differentiable`. `Kernel.norm` takes the kernel parameters,
  `norm(k, *params)`.
- `FiniteTransitionKernel` returns $(\tilde k/H_f)^2\,\overline{I^2}$ and its
  `norm` no longer depends on the last kernel call.

### Fixed

- The binned model's `jacobian` returned $\partial\Omega_{\rm GW}/\partial A_i$
  instead of the derivative in its parameters $\theta_i = \log_{10}A_i$,
  i.e. it was missing a factor $\ln 10\,A_i$ per column. It is now computed
  by automatic differentiation.
- The binned model interpolated $\log\Omega_{\rm GW}$ linearly in $k$
  between its table points, not in $\log k$ as documented. Values at the
  table points are unchanged.

- `InstantEMDKernel` was a factor 4 too large. It now agrees with the
  closed forms of [Inomata et al. 2019](https://arxiv.org/abs/1904.12879).

### Removed

- `OmegaGWjax` and `OmegaGWms` (public 1.0.x line), and `sigway.ms_solver`.
- `sigway.single_field`, `sigway.binned_pzeta` and
  `sigway.interactive_plot_pzeta`; the k, N and H conversions moved from
  `sigway.utils` to `sigway.perturbations.inflation.common`.
- `utils.simpson_uniform`, `utils.simpson_nonuniform` and their helpers;
  `integrators.simpson_weights_uniform` / `simpson_weights_nonuniform`
  give the weights.
- The `sigw-kernels` pip extra: PyPI does not accept dependencies given as
  a git URL. Install SIGWKernels from its repository, see the installation
  page.

### Updating from 1.x

| 1.x | 2.0 |
|---|---|
| `OmegaGW(P, K, s=s, t=t)` | `OmegaGW(P, K, GridIntegrator(s, t))`, or `OmegaGW(P, K)` for automatic nodes |
| `SimpsonIntegrator(s, t)` | `GridIntegrator(s, t)` |
| `GaussLegendreIntegrator(k_max, n_t_pole=..., n_t_far=...)` | `GaussLegendreIntegrator(k_max, n_near=..., n_far=...)` |
| `PoltergeistKernel` / `poltergeist_cpp` | `FiniteTransitionKernel` / `sigw_kernels` |
| `kernel.resonant_t` | `kernel.t_singular(*params)` |
| a custom `norm` of $1/12$ | $1/6$, since `polynomial` lost its factor 2 |
| `OmegaGW(..., f=f, upsample=True)` | `OmegaGW(..., interp_grid=f)` |
| `from sigway.single_field import SingleFieldPerturbations` | `from sigway.perturbations import SingleFieldPerturbations` |
| `from sigway.binned_pzeta import Binned_P_zeta` | `from sigway.binned import BinnedOmegaGW` |
| `Binned_P_zeta(name, label, nbins=n)` | `BinnedOmegaGW(nbins=n)` |
| `model.template(f, *theta)` | `model(f, *theta)` |
| `model.d1(i, f, *theta)` | `model.jacobian(f, theta)[:, i]`, now $\partial/\partial\log_{10}A_i$ |
| `Binned_P_zeta(..., norm=c)` with a callable `c` | `BinnedOmegaGW(norm=lambda k: c(k) / 6)` |
| `model.fp`, `model.fk` | `model.edges`, `model.k_table` |

## 1.0.1 and earlier

See the releases on GitHub.
