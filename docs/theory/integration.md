# Integration

SIGWAY evaluates

$$
\Omega_{\rm GW}(k) = \mathcal N(k)\int_0^\infty\!\mathrm dt\int_0^1\!\mathrm ds\;
\mathcal G(t,s)\,\overline{I^2}(t,s,k)\,\mathcal P_\zeta(uk)\,\mathcal P_\zeta(vk)
$$

as a weighted sum over nodes $(s_i, t_i)$. This page covers the variables and
where the integrand needs care; the options are in the
[guide](../guide/integration.md).

## The variables

In $(u,v)$ the domain is the band $|1-v| \le u \le 1+v$, $v \ge 0$, the
triangle inequality of $\mathbf k = \mathbf q + (\mathbf k - \mathbf q)$. The
substitution

$$
t = u+v-1,\qquad s = u-v,\qquad \mathrm du\,\mathrm dv = \tfrac12\,\mathrm ds\,\mathrm dt
$$

maps it onto the strip $t \in [0,\infty)$, $s\in[-1,1]$. The integrand is
symmetric under $u\leftrightarrow v$, i.e. even in $s$, so $s\in[0,1]$ covers
it and cancels the $\tfrac12$. In these variables the geometric factor is

$$
\mathcal G(t,s)=\left[\frac{t\,(2+t)\,(s^2-1)}{(1-s+t)\,(1+s+t)}\right]^2 .
$$

The $t$ direction carries the scale: at output $k$ a source at $k_{\rm src}$
contributes where $u, v \approx k_{\rm src}/k$, i.e. $t \approx 2k_{\rm src}/k$.
Low frequencies therefore need large $t$. For a source that vanishes above
$k_{\max}$, the integrand is zero outside $u, v \le k_{\max}/k$, which in
$(s,t)$ is

$$
t \le t_{\rm cap} = \frac{2k_{\max}}{k} - 1, \qquad s \le t_{\rm cap} - t ,
$$

and nothing is produced above $k = 2k_{\max}$.

## Where the integrand is not smooth

The scalar modes oscillate with sound speed $c_s$ and the GW with speed 1.
When $u+v = 1/c_s$ the source and the GW stay in phase, and the kernel is not
smooth at

$$
t_{\rm res} = \frac{1}{c_s} - 1 .
$$

In radiation domination $c_s^2 = 1/3$ and $t_{\rm res} = \sqrt3-1$: the kernel
has a logarithmic divergence there and a step. For constant $w$,
$t_{\rm res} = 1/\sqrt w - 1$ moves with $w$; the kernel has a step there and,
for $w > 1/3$, an integrable divergence $|t-t_{\rm res}|^{2b}$ with
$b = (1-3w)/(1+3w) < 0$. After a sudden transition from matter
domination the resonance becomes a delta function in $t$.

Each kernel lists these points in `t_singular`, and a resonance term in
`overline_Isq_resonance`: the coefficient of a delta function, or the
kernel's own integral over a core of half-width `t_core` around the point.
For a delta function the $t$ integral is trivial,

$$
\int\!\mathrm dt\;\delta(t-t_{\rm res})\,F(t,s) = F(t_{\rm res},s),
$$

so it adds one $s$ integral on the line $t = t_{\rm res}$.

## Node placement

`SimpsonIntegrator` and `GaussLegendreIntegrator` split the $t$ axis at every
singular point $\tau$ and place the nodes of the segments on either side by

$$
t = \tau \pm \ell\,q^4,
$$

with $q$ on a uniform (Simpson) or Gauss-Legendre grid on $[0,1]$ and $\ell$
the segment length. Since $\mathrm dt = 4\ell q^3\,\mathrm dq$, a divergence
$|t-\tau|^p$ becomes $q^{4p+3}$, which is bounded for $p \ge -3/4$, and a
logarithm or a step at $\tau$ sits at the end of a segment. The nodes are a
smooth function of $\tau$, so a singular point that moves with a parameter
moves the nodes with it, and $\Omega_{\rm GW}$ stays differentiable in that
parameter. Above the last singular point a geometric segment carries the tail
to $t_{\max}$.

With a source cutoff, `GaussLegendreIntegrator` integrates the triangle
$s \le t_{\rm cap} - t$ exactly and splits $t$ additionally at the kink
$t = t_{\rm cap}-1$, where the $s$ range changes from $[0,1]$ to
$[0, t_{\rm cap}-t]$. For a single singular point its nodes are those of
SIGWKernels.

`GridIntegrator` uses the grids it is given and does not split anywhere.
