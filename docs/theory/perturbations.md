# Scalar perturbations

## The primordial spectrum

The source of the induced GWs is the comoving curvature perturbation $\zeta$.
Its power spectrum is defined by

$$
\langle \zeta_{\mathbf k}\,\zeta_{\mathbf k'}\rangle
= (2\pi)^3\,\delta^3(\mathbf k+\mathbf k')\,\frac{2\pi^2}{k^3}\,
\mathcal P_\zeta(k).
$$

SIGWAY treats $\zeta$ as Gaussian, so this two-point function is all the
[master formula](index.md#the-master-formula) needs; see
[Non-Gaussianity](non_gaussianity.md) for what that leaves out. After horizon
entry $\zeta$ sets the initial amplitude of the Newtonian potential $\Phi$,
whose evolution depends on the expansion history and is part of the kernel
([Thermal histories](thermal_histories.md)).

$\mathcal P_\zeta \approx 2.1\times10^{-9}$ on CMB scales; an observable SIGW
background needs it enhanced by several orders of magnitude on much smaller
scales. A common phenomenological shape is a
log-normal peak,

$$
\mathcal P_\zeta(k) = \frac{A_s}{\sqrt{2\pi}\,\Delta}
\exp\!\left[-\frac{\ln^2(k/k_\star)}{2\Delta^2}\right],
$$

which `AnalyticPerturbations` takes like any other closed form.

## Single-field inflation

During inflation the comoving curvature perturbation $\zeta$ is most cleanly evolved
through the gauge-invariant **Mukhanov–Sasaki (MS) variable** $v_k = z\,\zeta_k$, where
$z = a\,\dot\phi/H$. Each Fourier mode obeys a forced-oscillator equation,

$$
\frac{\mathrm{d}^2 v_k}{\mathrm{d}\eta^2}
+ \left(k^2 - \frac{1}{z}\frac{\mathrm{d}^2 z}{\mathrm{d}\eta^2}\right) v_k = 0 ,
$$

with $\eta$ the conformal time. Deep inside the horizon ($k \gg aH$) the $k^2$ term
dominates and the mode oscillates like a flat-space (Bunch–Davies) vacuum; as the mode
crosses the horizon the $z''/z$ term takes over and $\zeta_k$ **freezes** to a constant.
The curvature power spectrum is read off from the frozen amplitude,

$$
\mathcal{P}_\zeta(k) = \frac{k^3}{2\pi^2}\,\bigl|\zeta_k\bigr|^2
= \frac{k^3}{2\pi^2}\,\left|\frac{v_k}{z}\right|^2 .
$$

### How `SingleFieldPerturbations` solves it

For a given potential $V(\phi)$ it proceeds in three steps (the code integrates in e-folds
$N=\ln a$ rather than conformal time):

1. **Background** — integrate the inflaton equation of motion together with the Friedmann
   equation to obtain $\phi(N)$ and $H(N)$, and hence $z(N)$.
2. **Modes** — for each comoving wavenumber $k$, evolve the MS equation from a sub-horizon
   Bunch–Davies initial condition (a few e-folds before horizon crossing) through to well
   after horizon crossing, where $\zeta_k$ has frozen.
3. **Spectrum** — evaluate $\mathcal{P}_\zeta(k)$ from the frozen modes.

## Binned spectrum

`Binned_P_zeta` writes the spectrum as constant amplitudes in logarithmic bins
$[p_i, p_{i+1})$ (Eq. (3.4) of [arXiv:2501.11320](https://arxiv.org/abs/2501.11320)),

$$
\mathcal P_\zeta(k) = \sum_i A_i\,\Theta(k-p_i)\,\Theta(p_{i+1}-k).
$$

$\Omega_{\rm GW}$ is then a quadratic form in the amplitudes,

$$
\Omega_{\rm GW}(k_m) = \mathcal N \sum_{i,j} C_{mij}\,A_i A_j ,
$$

with

$$
\begin{aligned}
C_{mij} = \int_0^\infty\!\mathrm dt\int_0^1\!\mathrm ds\;
&\mathcal G\,\overline{I^2}\;
\Theta(uk_m-p_i)\,\Theta(p_{i+1}-uk_m)\\
&\times\Theta(vk_m-p_j)\,\Theta(p_{j+1}-vk_m),
\end{aligned}
$$

with the coefficients computed once for a given kernel and binning. The
parameters are $\theta_i = \log_{10}A_i$.
