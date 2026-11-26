# Thermal histories

The kernel $\overline{I^2}$ is where the expansion history enters. This page
lists the kernels SIGWAY ships, what each assumes, its parameters and its
conventions. The master formula and the $(s,t)$ variables are on the
[theory page](index.md).

| kernel | era | parameters | $k$-dependent | singular points | default norm |
|---|---|---|---|---|---|
| `RadiationKernel` | radiation domination | — | no | $t=\sqrt3-1$ | `'RD'` |
| `ConstantWKernel` | constant $w$ | `w` | through the norm | $t=1/\sqrt w-1$ | `'RD'` |
| `InstantEMDKernel` | early matter, sudden reheating | `etaR` | yes | $t=\sqrt3-1$ (+ delta term) | `'CT'` |
| `FiniteTransitionKernel` | early matter, gradual reheating | `beta_tilde`, `T_R` | yes | $t=\sqrt3-1$ | present-day $h^2$ |
| `PureMDKernel` | eternal matter domination (reference) | — | no | — | `'CT'` |

## Normalisation

`OmegaGW` returns

$$
\Omega_{\rm GW}(k) = \mathcal N(k) \int_0^\infty\!\mathrm dt \int_0^1\!\mathrm ds\;
\mathcal G(t,s)\,\overline{I^2}(t,s,k)\,\mathcal P_\zeta(uk)\,\mathcal P_\zeta(vk),
$$

with $\mathcal G$ the geometric factor ([polynomial][sigway.kernels.polynomial])
and $\mathcal N$ the kernel's `norm`. The presets are

- `'CT'` / `'bare'`: $\mathcal N = 1/6$, the energy fraction at the time the
  kernel refers to;
- `'RD'`: $\mathcal N = c_g\,\Omega_{r,0}h^2/6$, i.e. $\Omega_{\rm GW}h^2$
  today for a source in radiation domination.

A float or a callable `norm(k)` replaces the preset.

## Radiation domination

`RadiationKernel` is the closed-form late-time kernel of
[Kohri & Terada (2018)](https://arxiv.org/abs/1804.08577), in the form of
Eqs. (4.21)–(4.22) of [arXiv:2501.11320](https://arxiv.org/abs/2501.11320).
It is independent of $k$. At $u+v = 1/c_s = \sqrt3$, i.e. $t = \sqrt3-1$, the
scalar modes resonate with the tensor: the kernel has a logarithmic
divergence and switches on a $\pi^2$ term there. The integrators split the
$t$ integral at that point.

## Constant equation of state

`ConstantWKernel` is the kernel for GWs induced during an era with constant
$w = p/\rho \in (0, 1)$ and adiabatic sound speed $c_s = \sqrt w$
([Domènech 2019](https://arxiv.org/abs/1912.05583)). It is built from
associated Legendre functions of index $b = (1-3w)/(1+3w)$; at $w=1/3$
($b=0$) it reduces to `RadiationKernel`.

**The spectrum.** The energy fraction just after the era ends carries a
factor $(k/k_{\rm rh})^{-2b}$, which accounts for the evolution of the GW
energy fraction before radiation domination; $k_{\rm rh}$ is the comoving
Hubble scale at the end of the era. SIGWAY applies it as
$(k/k_{\rm ref})^{-2b}$ in `norm`, with a reference scale you choose:

- `k_ref` $= k_{\rm rh}$ makes the $\mathcal P_\zeta$ amplitude the
  physical one;
- any other pivot makes the fitted amplitude
  $A_{\rm eff} = (k_{\rm rh}/k_{\rm ref})^{b} A$. $A$ and $k_{\rm rh}$ are
  degenerate through this factor, so in a fit `k_ref` is usually fixed at a
  scale inside the band.

**The resonance moves with $w$.** It sits at $u + v = 1/c_s$, i.e.
$t_{\rm res}(w) = 1/\sqrt w - 1$. The kernel has a step there and, for
$w > 1/3$, an integrable divergence $|t - t_{\rm res}|^{b}$. A fixed $t$ grid
lets $t_{\rm res}$ slide across the nodes as $w$ changes, which makes
$\Omega_{\rm GW}$ jump with $w$ (by 1–9% in a realistic case) and its
$w$-derivative wrong by up to two orders of magnitude.
[SimpsonIntegrator][sigway.integrators.SimpsonIntegrator] and
[GaussLegendreIntegrator][sigway.integrators.GaussLegendreIntegrator] read
$t_{\rm res}(w)$ from the kernel and cluster their nodes around it, so the
result is smooth and differentiable in $w$.
[GridIntegrator][sigway.integrators.GridIntegrator] uses your grid as given.

**Numerics.** The Legendre combination
$G(b,y) = |1-y^2|^b\,[\mathrm{P}\mathrm{P} + \tfrac{4}{\pi^2}(\mathrm{Q}\mathrm{Q}
+ \mathrm{Q_L}\mathrm{Q_L})]$ is evaluated by a precomputed two-dimensional
Chebyshev interpolant over $b \in [-1/2, 1]$ (`sigway.special`), which is fast,
jittable and smooth in $w$. Against the exact hypergeometric series it agrees
pointwise within $10^{-3}$ (median) and $\Omega_{\rm GW}$ within
$2\times10^{-3}$ over the bulk of the spectrum. `scripts/generate_w_kernel_cheby.py` regenerates the
table.

## Early matter domination with sudden reheating

`InstantEMDKernel` describes modes that enter the horizon in an early
matter-dominated era ending instantaneously at conformal time $\eta_R$
([Inomata et al. 2019](https://arxiv.org/abs/1904.12879)). The kernel depends
on $k$ through $x_R = k\eta_R$ and has two pieces: a smooth large-$v$ part and
a delta-function term in $t$ at $t = \sqrt3 - 1$ from the sound-horizon
resonance after the transition (`overline_Isq_delta`). The scalar spectrum
is cut at $k_{\max}$, so the integrand stops on a line in $(s,t)$.
Use `GaussLegendreIntegrator(k_max=...)`, which integrates exactly that
domain.

## Early matter domination with gradual reheating

`FiniteTransitionKernel` follows the same history with a transition of
finite duration, computed numerically by the
[SIGWKernels](https://github.com/ayagh19/SIGWKernels) C++ extension
(`sigw_kernels`). It solves the background, the scalar perturbations and the
tensor Green's function through the transition. The parameters are

- `beta_tilde`, the sharpness of the transition (larger is faster);
- `T_R`, the reheating temperature in GeV, which sets $\eta_R$ and so the
  frequency scale.

The C++ core works in tilde units, $\tilde k = k\eta_R$; the kernel converts
from SIGWAY's $k = 2\pi f$. It returns
$\overline{I^2}\,(\tilde k/H_f)^2$, evaluated at a late time $\eta_f$ that
the C++ core chooses per batch, and `norm` is $1/6$ times the transfer to
today. The call goes through `jax.pure_callback`: models with this kernel
trace under `jit`, and `OmegaGW.jacobian` uses finite differences.

Resolution is controlled by `transfer_rtol`, `max_transfer_nodes` and
`bg_n_points` on the kernel and by the node counts of the integrator. The
default integrator for a source with a cutoff is
`GaussLegendreIntegrator(k_max=...)`, whose grid for a single singular point
is the one SIGWKernels uses itself.

See also [Inomata et al. 2019b](https://arxiv.org/abs/1904.12878) for an
earlier treatment of a gradual transition.

## Pure matter domination

`PureMDKernel` is the constant $\overline{I^2} = 18/25$ of a universe that
stays matter-dominated. It is unphysical on its own and is kept as a
reference for cross-checks.

## Writing a kernel

A kernel subclasses [Kernel][sigway.kernels.Kernel] and implements

- `overline_Isq(t, s, k, *params)`, broadcasting over its array arguments;
- `param_names`, the names of `params`;
- `t_singular(*params)`, the points in $t$ where the kernel is not smooth,
  if any (they may depend on the parameters);
- `overline_Isq_delta(t, s, k, *params)` if the kernel has a delta-function
  term at those points;
- `norm(k, *params)` if the prefactor depends on the parameters.

Set `differentiable = False` if jax cannot differentiate it (a call to
external code through `jax.pure_callback`), and list in `nonsmooth_params`
the parameters whose derivative should be taken by finite differences.
