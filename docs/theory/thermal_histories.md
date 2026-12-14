# Thermal histories

The expansion history enters through the kernel $\overline{I^2}$. This page
gives the kernel of each history SIGWAY ships, in the form the code evaluates.
Usage is in the [guide](../guide/thermal_histories.md).

## The kernel

The tensor mode is sourced by products of the Newtonian potential $\Phi$ of two
scalar modes with momenta $uk$ and $vk$. With the Green's function of the
tensor equation,

$$
G_k''(\eta,\bar\eta) + \left(k^2 - \frac{a''}{a}\right)G_k(\eta,\bar\eta)
= \delta(\eta-\bar\eta),
$$

the solution is written as

$$
h_k(\eta) \propto \zeta_{uk}\,\zeta_{vk}\, I(u,v,x),
$$

$$
I(u,v,x) = \int_0^{x}\mathrm d\bar x\;\frac{a(\bar\eta)}{a(\eta)}\,
k\,G_k(\eta,\bar\eta)\,f(u,v,\bar x),
$$

where the source function $f$ is quadratic in $\Phi$ and its derivative, and
$\Phi$ obeys (adiabatic perturbations, no anisotropic stress)

$$
\Phi'' + 3\mathcal H\,(1+c_s^2)\,\Phi' + c_s^2k^2\,\Phi = 0 .
$$

$\overline{I^2}$ is $I^2$ averaged over the GW oscillations. Both $G_k$ and
$\Phi$ depend on the history, which is why the kernel does. The kernel objects
return $(k/\mathcal H)^2\,\overline{I^2}$ at a time when the source has
decayed and this combination is constant; the [master formula](index.md)
then needs only the normalisation $\mathcal N$. A review of the formalism for
general $w$ is
[Domènech (2021)](https://arxiv.org/abs/2109.01398).

## Radiation domination

With $c_s^2 = 1/3$ the kernel has a closed form
([Kohri & Terada 2018](https://arxiv.org/abs/1804.08577), Eq. (26); Eqs.
(4.21)–(4.22) of [arXiv:2501.11320](https://arxiv.org/abs/2501.11320)):

$$
\overline{I^2_{\rm RD}}(u,v,x\to\infty) = \frac{1}{2x^2}\,I_A^2\left(I_B^2+I_C^2\right),
$$

$$
\begin{aligned}
I_A &= \frac{3(u^2+v^2-3)}{4u^3v^3},\\
I_B &= -4uv + (u^2+v^2-3)\ln\left|\frac{3-(u+v)^2}{3-(u-v)^2}\right|,\\
I_C &= \pi\,(u^2+v^2-3)\,\Theta\!\left(u+v-\sqrt3\right).
\end{aligned}
$$

Since $\mathcal H = 1/\eta$, `RadiationKernel` returns
$x^2\,\overline{I^2_{\rm RD}}$, which is independent of $k$. The logarithm
diverges and $I_C$ switches on at $u+v=\sqrt3$, the resonance $t=\sqrt3-1$.

## Constant equation of state

For constant $w = c_s^2 \in (0,1)$ the scale factor grows as
$a\propto\eta^{1+b}$ with

$$
b = \frac{1-3w}{1+3w},
$$

and $\Phi$ and $G_k$ are Bessel functions. The oscillation-averaged kernel,
taken at the end of the era and expressed through $\mathcal P_\zeta$, is
([Domènech 2020](https://arxiv.org/abs/1912.05583); Eq. (4.14) of the
[review](https://arxiv.org/abs/2109.01398), in SIGWAY's normalisation)

$$
\begin{aligned}
\overline{I^2_w}(u,v) = \frac{2\,C_b}{c_s^4u^2v^2}\,|1-y^2|^b\,
\Big\{&\big(\mathsf P_b^{-b}(y)+\tfrac{b+2}{b+1}\mathsf P_{b+2}^{-b}(y)\big)^2\\
&+\tfrac{4}{\pi^2}\big(\mathsf Q_b^{-b}(y)+\tfrac{b+2}{b+1}\mathsf Q_{b+2}^{-b}(y)\big)^2\Big\}
\end{aligned}
$$

for $c_s(u+v)>1$, and

$$
\begin{aligned}
\overline{I^2_w}(u,v) = \frac{2\,C_b}{c_s^4u^2v^2}\,&|1-y^2|^b\\
&\times\tfrac{4}{\pi^2}\big(\mathcal Q_b^{-b}(-y)+2\tfrac{b+2}{b+1}\mathcal Q_{b+2}^{-b}(-y)\big)^2
\end{aligned}
$$

for $c_s(u+v)<1$, with

$$
y = 1-\frac{1-c_s^2(u-v)^2}{2c_s^2uv},
$$

$$
C_b = (1+b)^{-2(1+b)}\,4^{2b}\,\Gamma^4\!\left(b+\tfrac32\right)
\left(\frac{b+2}{2b+3}\right)^2 .
$$

$\mathsf P$, $\mathsf Q$ are Ferrers functions ($|y|<1$) and $\mathcal Q$ the
associated Legendre function of the second kind ($|y|>1$). At $w=1/3$ ($b=0$)
this is the radiation kernel.

The energy fraction at the end of the era carries a factor
$(k/k_{\rm rh})^{-2b}$, with $k_{\rm rh}$ the comoving Hubble scale at the end
of the era. `ConstantWKernel` applies it in `norm` as $(k/k_{\rm ref})^{-2b}$.

The resonance sits at $c_s(u+v)=1$, $t = 1/\sqrt w - 1$, where $y=-1$.

**Evaluation.** The bracket times $|1-y^2|^b$ is evaluated from a precomputed
two-dimensional Chebyshev interpolant in $(b, y)$ over $b\in[-1/2, 1]$
(`sigway.special`), which is fast, jittable and smooth in $w$. For
$|y|<1/2$ the interpolant is of the function itself in $(b, y^2)$, since it
vanishes at $w=1/3$, $y=0$; elsewhere it is of its logarithm in
$\log|1-|y||$. Against the Legendre functions (mpmath) it agrees within
$10^{-5}$ for $|y|<1$ and $10^{-4}$ for $|y|>1$.
`python -m sigway.special._generate_constant_w_cheby` regenerates the table.

The table covers $d = |1-|y|| \ge 10^{-4}$. Closer to the branch points
$y=\pm1$ the bracket times $|1-y^2|^b$ is, up to $O(d)$,

$$
\pi^2 G = (p + q\,d^b)^2 \;\; (|y|>1), \qquad
\pi^2 G = p^2 + 2pq\cos(\pi b)\,d^b + q^2 d^{2b} \;\; (|y|<1),
$$

$$
q = \Gamma(-b)\frac{2b+3}{b+1}, \qquad
p = 2^b\,\Gamma(b)\left[\frac{1}{\Gamma(2b+1)}
    + \frac{2(b+2)}{(b+1)\,\Gamma(2b+3)}\right],
$$

which at $b=0$ is the $\ln^2 d$ of the radiation kernel. Two regions use it.

* $y\to1$ is large $t$, the infrared tail of the spectrum below about
  $f_{\rm peak}/100$. The kernel continues with the expansion there, which
  gives $\Omega_{\rm GW}\propto f^{3-2|b|}$.
* $y\to-1$ is the resonance, where $G\propto|t-t_{\rm res}|^{2b}$ diverges
  for $w>1/3$, more steeply than any grid resolves as $w\to1$. The kernel
  declares a core $|t-t_{\rm res}| < 10^{-4}/(4\sqrt w)$ (`t_core`) and
  returns the integral of the expansion over it in closed form
  (`overline_Isq_resonance`). `SimpsonIntegrator` and `GaussLegendreIntegrator`
  end their clusters at the edges of the core and add that term. With
  default settings $\Omega_{\rm GW}$ is then within $4\times10^{-4}$ of a
  reference built from the Legendre functions for $0.05\le w\le0.95$. A
  `GridIntegrator` grid running through the resonance does not get the core
  term and is only accurate for $w\lesssim1/3$.

## Early matter domination

An early matter-dominated era ($w=0$, $c_s=0$) ends with reheating at
conformal time $\eta_R$. During the matter era $\Phi$ is constant, so modes
that entered the horizon then keep their full amplitude until the transition.
Afterwards they oscillate in radiation domination and source GWs, most
strongly at the resonance $u+v=\sqrt3$. The scale factor is

$$
\frac{a}{a_R} = \begin{cases}(\eta/\eta_R)^2 & \eta\le\eta_R\\
2\eta/\eta_R-1 & \eta>\eta_R\end{cases}
$$

Perturbation theory breaks down for modes that grow non-linear during the
matter era, so the scalar spectrum is cut at $k_{\max}$, below the scale that
becomes non-linear. Nothing is produced above $2k_{\max}$.

### Sudden reheating

If the transition is instantaneous, $\Phi$ starts oscillating at $\eta_R$ with
its full amplitude. For $x_R = k\eta_R \gg 1$ the kernel has two parts
([Inomata et al. 2019](https://arxiv.org/abs/1904.12879), App. B; Eqs.
(4.23)–(4.26) of [arXiv:2501.11320](https://arxiv.org/abs/2501.11320)):

- a smooth part, dominated by large $u\sim v$,

$$
\overline{I^2_{\rm LV}} \simeq \frac{9\,t^4x_R^8}{2^{17}5^4}
\left[4\,\mathrm{Ci}^2(x_R/2) + \left(\pi-2\,\mathrm{Si}(x_R/2)\right)^2\right];
$$

- a resonant part, concentrated within $|t-t_0|\lesssim 2\sqrt3/x_R$ of
  $t_0 = \sqrt3-1$,

$$
\overline{I^2_{\rm res}} \simeq Y\,
\frac{9\,(t^2+2t+s^2-5)^4\,x_R^8}{2^{17}5^4\,(1-s+t)^2(1+s+t)^2}\,
\mathrm{Ci}^2\!\left(\frac{|t-t_0|\,x_R}{2\sqrt3}\right),
$$

  with $Y = 2.3$ a fit factor for the integration boundary.

Since the resonant part is far narrower than any feature of the source,
`InstantEMDKernel` treats it as a delta function at $t_0$ with weight

$$
\int\!\mathrm dt\;\mathrm{Ci}^2\!\left(\frac{|t-t_0|\,x_R}{2\sqrt3}\right)
= \frac{4\sqrt3}{x_R}\int_0^1\!\mathrm dy\;\mathrm{Ci}^2(y)
\approx \frac{7.977}{x_R},
$$

so the resonance adds a single $s$ integral at $t=t_0$
([Integration](integration.md#where-the-integrand-is-not-smooth)). The kernel
depends on $k$ through $x_R$; `etaR` is its parameter.

### Gradual reheating

For a transition of finite duration the background, $\Phi$ and $G_k$ are
solved numerically through the transition. `FiniteTransitionKernel` calls the
[SIGWKernels](https://github.com/ayagh19/SIGWKernels) C++ code for this. The
matter decays into radiation at a rate that switches on smoothly around
$\eta_R$:

- `beta_tilde` sets how fast the rate switches on; the transition lasts about
  $\eta_R/\tilde\beta$;
- `T_R`, the reheating temperature in GeV, fixes $\eta_R$ and so the frequency
  scale.

The code works in units of $\eta_R$, $\tilde k = k\eta_R$. It returns
$(\tilde k/\tilde{\mathcal H}_f)^2\,\overline{I^2}$ at a late time $\eta_f$ in
radiation domination, and `norm` is $1/6$ times the transfer to today.

A mode sees the transition as sudden if it oscillates slowly compared with
the transition, $\tilde k \ll \tilde\beta$, and as gradual if
$\tilde k \gg \tilde\beta$, in which case $\Phi$ decays adiabatically and the
resonant enhancement is lost
([Inomata et al. 2019b](https://arxiv.org/abs/1904.12878);
[Pearce et al. 2024](https://arxiv.org/abs/2311.12340)).

## Pure matter domination

In a universe that stays matter-dominated, $\Phi$ is constant and the kernel
saturates at $\overline{I^2_{\rm MD}} = 18/25$. `PureMDKernel` returns this
constant. It is not a physical history and is kept for cross-checks.
