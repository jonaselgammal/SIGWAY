# Overview

A quick reference for the physics SIGWAY implements. Conventions follow
[arXiv:2501.11320](https://arxiv.org/abs/2501.11320). The pages that follow give the
equations for each part: [Scalar perturbations](perturbations.md),
[Thermal histories](thermal_histories.md), [Integration](integration.md) and
[Non-Gaussianity](non_gaussianity.md).

## Scalar-induced gravitational waves

Cosmological perturbation theory decouples scalar, vector and tensor modes only at
**linear** order. At **second order** the Einstein equations couple them: a pair of
first-order scalar (curvature) perturbations sources a tensor mode. If the primordial
curvature power $\mathcal{P}_\zeta$ is strongly enhanced on some small scale — say by a
feature in inflation — the tensor modes induced when those scales re-enter the horizon
form a sizeable **stochastic gravitational-wave background** today. Because the source is
quadratic in the scalars, the signal is **second order in $\mathcal{P}_\zeta$** and peaks
at a frequency set by the enhancement scale.

Splitting the metric tensor perturbation into Fourier modes $h_{\mathbf k}$, the
transverse-traceless part obeys a forced oscillator equation,

$$
h_{\mathbf k}'' + 2\mathcal{H}\,h_{\mathbf k}' + k^2 h_{\mathbf k} = 4\,S_{\mathbf k},
$$

where $' = \partial_\eta$, $\mathcal H = a'/a$, and the source $S_{\mathbf k}$ is a
convolution **quadratic in the first-order scalar potential** $\Phi$ (itself fixed by
$\zeta$ and an era-dependent transfer function). Solving with the Green's function and
projecting onto the GW energy density gives the result below.

## The master formula

Averaging over the sub-horizon oscillations, the induced **tensor power spectrum** is a
double integral over two internal momenta, $u=|\mathbf k-\mathbf q|/k$ and $v=q/k$:

$$
\begin{aligned}
\overline{\mathcal{P}_h(\eta,k)} =
4\int_0^{\infty}\!\mathrm{d}v \int_{|1-v|}^{1+v}\!\mathrm{d}u\;
&\left[\frac{4v^2-\left(1+v^2-u^2\right)^2}{4uv}\right]^{2}\\
&\times\overline{I^{2}(u,v,k\eta)}\;
\mathcal{P}_\zeta(uk)\,\mathcal{P}_\zeta(vk).
\end{aligned}
$$

The square bracket is the geometric (polarisation) factor; $\overline{I^2}$ is the
**kernel** — the time-integrated transfer function for the source era (next section). The
GW energy-density fraction follows from

$$
\Omega_{\mathrm{GW}}(k,\eta)=\frac{1}{24}\left(\frac{k}{\mathcal H(\eta)}\right)^{2}
\overline{\mathcal{P}_h(\eta,k)},
$$

which during radiation domination becomes time-independent (the source decays). Redshifted
to today,

$$
\Omega_{\mathrm{GW},0}(k)\,h^2 = c_g\,\Omega_{r,0}h^2\,\Omega_{\mathrm{GW}}(k),
\qquad
c_g=\frac{g_*(T)}{g_*^{0}}\left(\frac{g_{*s}^{0}}{g_{*s}(T)}\right)^{4/3},
$$

with $\Omega_{r,0}h^2\approx4.2\times10^{-5}$ and $c_g \approx 0.39$ for the
Standard Model.

### In the code's $(s,t)$ variables

The integrators do not work in $(u,v)$ directly. Inverting Eq. (4.19) of the paper,
they substitute

$$u=\frac{t+s+1}{2},\qquad v=\frac{t-s+1}{2},$$

which maps the triangular $(u,v)$ domain onto a **rectangle**, $t\in[0,\infty)$,
$s\in[-1,1]$, with Jacobian $\mathrm{d}u\,\mathrm{d}v=\tfrac12\,\mathrm{d}s\,\mathrm{d}t$;
the integrand is even in $s$, so $s\in[0,1]$ covers it with the $\tfrac12$ cancelled.
The geometric factor becomes the rational function

$$\mathcal{G}(t,s)=\left[\frac{t\,(2+t)\,(s^2-1)}{(1-s+t)\,(1+s+t)}\right]^2,$$

and with the prefactor from the energy density the quantity SIGWAY evaluates is

$$
\begin{aligned}
\Omega_{\mathrm{GW}}(k) = \frac16 \int_0^{\infty}\!\mathrm{d}t \int_0^{1}\!\mathrm{d}s\;
&\mathcal{G}(t,s)\,\left(\frac{k}{\mathcal H}\right)^{2}\overline{I^2(u,v,k\eta)}\\
&\times\mathcal{P}_\zeta(uk)\,\mathcal{P}_\zeta(vk).
\end{aligned}
$$

The kernel objects return $(k/\mathcal H)^2\,\overline{I^2}$, which no longer depends on
time once the source has decayed; [Thermal histories](thermal_histories.md) gives it for
each expansion history. The prefactor is the kernel's `norm`:

| preset | $\mathcal N$ | gives |
|---|---|---|
| `'CT'`, `'bare'` | $1/6$ | the energy fraction at the time the kernel refers to |
| `'RD'` | $c_g\,\Omega_{r,0}h^2/6$ | $\Omega_{\mathrm{GW},0}h^2$ today, for GWs induced in radiation domination |

How the double integral is evaluated is on [Integration](integration.md).

## Symbols

| symbol | meaning |
|---|---|
| $\eta$, $\mathcal H = a'/a$ | conformal time, conformal Hubble rate |
| $k = 2\pi f$ | GW wavenumber |
| $u = \lvert\mathbf k-\mathbf q\rvert/k$, $v = q/k$ | internal momenta of the two scalar modes |
| $t = u+v-1$, $s = u-v$ | integration variables, $t\in[0,\infty)$, $s\in[0,1]$ |
| $x = k\eta$ | dimensionless time |
| $\mathcal P_\zeta$ | primordial curvature power spectrum |
| $\Phi$ | Newtonian potential |
| $\overline{I^2}$ | oscillation-averaged kernel |
| $\mathcal G(t,s)$ | geometric factor |
| $\mathcal N$ | normalisation |
| $w$, $c_s$ | equation of state, sound speed |
| $\eta_R$ | end of an early matter era |

## What SIGWAY ships

| $\mathcal P_\zeta$ | |
|---|---|
| `AnalyticPerturbations` | any closed form |
| `SingleFieldPerturbations` | single-field inflation, Mukhanov-Sasaki solver |
| `Binned_P_zeta` | free amplitudes in $k$ bins |

| kernel | history | parameters | not smooth at |
|---|---|---|---|
| `RadiationKernel` | radiation domination | | $t=\sqrt3-1$ |
| `ConstantWKernel` | constant $w$ | $w$ | $t=1/\sqrt w-1$ |
| `InstantEMDKernel` | early matter domination, sudden reheating | $\eta_R$ | $t=\sqrt3-1$ (delta term) |
| `FiniteTransitionKernel` | early matter domination, gradual reheating | $\tilde\beta$, $T_R$ | $t=\sqrt3-1$ |
| `PureMDKernel` | matter domination (reference) | | |

| integrator | nodes |
|---|---|
| `SimpsonIntegrator` | Simpson, split and clustered at the singular points |
| `GaussLegendreIntegrator` | Gauss-Legendre, same layout, exact domain of a source with a cutoff |
| `GridIntegrator` | Simpson on your grids |
