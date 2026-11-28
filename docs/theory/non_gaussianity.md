# Non-Gaussianity

The [master formula](index.md#the-master-formula) is the **Gaussian** result. To see why, note that the GW
two-point function is sourced by a **four-point function** of $\zeta$ (since
$h\sim\zeta^2$):

$$
\langle h\,h\rangle \;\sim\; \langle \zeta^2\,\zeta^2\rangle
=\underbrace{\langle\zeta\zeta\rangle\langle\zeta\zeta\rangle}_{\text{disconnected}}
\;+\;\underbrace{\langle\zeta\zeta\zeta\zeta\rangle_{c}}_{\text{connected}} .
$$

If $\zeta$ is Gaussian, Wick's theorem keeps only the **disconnected** part, which is
exactly the $\mathcal{P}_\zeta(uk)\,\mathcal{P}_\zeta(vk)$ product in the double integral.
**Primordial non-Gaussianity** adds the **connected** piece — the curvature
**trispectrum** $T_\zeta$, and (through the quadratic source) terms built from the
**bispectrum** $B_\zeta$:

$$
\Omega_{\mathrm{GW}} = \Omega_{\mathrm{GW}}^{(G)}\!\left[\mathcal{P}_\zeta^2\right]
\;+\;\Omega_{\mathrm{GW}}^{(\mathrm{NG})}\!\left[B_\zeta,\,T_\zeta\right].
$$

For local-type non-Gaussianity,
$\zeta=\zeta_g+\tfrac{3}{5}f_{\mathrm{NL}}\!\left(\zeta_g^2-\langle\zeta_g^2\rangle\right)+\dots$,
the extra contributions scale as $f_{\mathrm{NL}}^2$ (plus Gaussian–NG cross terms) and can
**dominate** the signal when the enhancement is itself produced non-linearly. SIGWAY
currently evaluates the **Gaussian** piece; the non-Gaussian contributions are an active
research direction.

This perturbative organisation (order by order in $B_\zeta$, $T_\zeta$, …) becomes unwieldy
when $f_{\mathrm{NL}}$ is large and many $n$-point functions contribute. A complementary,
**fully non-perturbative** route works on a *lattice*: Piccoli (2026),
[*A Fast Method to Compute Scalar Induced Gravitational Waves on a Lattice with Primordial
Non-Gaussianities*](https://arxiv.org/abs/2605.27231), generates real-space realisations of
$\zeta$ with **arbitrary statistics** and measures $\Omega_{\mathrm{GW}}$ directly from them
— so it is agnostic to the form (local, non-local, …) and captures non-Gaussianity **at all
orders** at once. The cost is tamed by decomposing the non-separable source kernel into
$\sim\!50$ *separable* terms via an eigenmode decomposition, each evaluated with FFT
convolutions; this drops the scaling from $\mathcal{O}(N^6)$ direct integration to
$\mathcal{O}(N_\alpha N^3 \log N)$, yielding non-Gaussian SIGW spectra in seconds on a GPU
(public code: `FLAN-SIGW`). It is the natural cross-check of the perturbative result when
non-Gaussianity is strong.

