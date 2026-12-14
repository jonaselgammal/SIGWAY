# Writing your own components

Each part of a model is a small base class. Subclass it and the result works
with `OmegaGW`, the integrators and the jacobian like the shipped components.

## A kernel

Subclass [Kernel][sigway.kernels.Kernel] and implement

- `overline_Isq(t, s, k, *params)`: the kernel, broadcasting over its array
  arguments;
- `param_names`: the names of `params`;
- `t_singular(*params)`: the points in $t$ where the kernel is not smooth (a
  step, a logarithm, an integrable divergence), which may depend on the
  parameters; the automatic integrators split the $t$ integral there;
- `overline_Isq_resonance(t, s, k, *params)`, if the kernel has a resonance
  term at those points: the coefficient of a delta function there, or the
  kernel's own integral over a core of half-width `t_core(*params)`;
- `norm(k, *params)`, if the prefactor depends on the parameters.

Set `k_dependent = True` if the kernel depends on $k$, `differentiable = False`
if jax cannot differentiate it (external code called through
`jax.pure_callback`), and list in `nonsmooth_params` the parameters whose
derivatives need finite differences.

As an example, a radiation-domination kernel with a free overall efficiency:

```python
from sigway.kernels import Kernel, I_sq_RD

class ScaledRadiationKernel(Kernel):
    param_names = ("eps",)
    _default_norm = "RD"

    def overline_Isq(self, t, s, k, eps):
        return eps * I_sq_RD(t, s, k)

    def t_singular(self, eps):
        return (jnp.sqrt(3.0) - 1.0,)

model = OmegaGW(perts, ScaledRadiationKernel())
model.parameter_names        # ('logAs', 'logDelta', 'logks', 'eps')
```

The variables $t$ and $s$ and the conventions for $\overline{I^2}$ are on
[Theory: overview](../theory/index.md).

## A primordial spectrum

For anything beyond a closed form, subclass
[ScalarPerturbations][sigway.perturbations.ScalarPerturbations] and implement
`__call__(k, *params)` and `param_names`. If the spectrum cannot be evaluated
inside jax, set `jittable = False`; a model with it is then not compiled. If it
is expensive, override `prepare(kint, *params)` to compute it once on the
wavenumbers the integrator needs and return a cheap `k -> P_zeta` callable, as
`SingleFieldPerturbations` does.

## An integrator

Subclass [Integrator][sigway.integrators.Integrator] and implement
`nodes(kernel, kvec, theta_pz, theta_k)`. It returns the bulk nodes
`(s, t, w, k)`, arrays broadcastable to a common shape whose last axis is the
output $k$, and the same for the kernel's resonance term, or `None`. The
weighted sum, the compilation and the normalisation are shared.
