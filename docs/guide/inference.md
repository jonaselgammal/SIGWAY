# Inference and differentiation

A model maps an ordered parameter vector to $\Omega_{\rm GW}(f)$, is
compiled with jax, and can be differentiated. That is what a sampler or a
Fisher forecast needs.

## Compilation

The integral is compiled on the first call and reused as long as the shape of
`f` and the model objects stay the same. Keep the frequency array fixed inside
a likelihood; a new shape compiles again. Changing a parameter value never
recompiles, including parameters that move a singular point of the kernel.

A model can also sit inside your own `jax.jit`, `jax.vmap` or `jax.grad`:

```python
@jax.jit
def loglike(theta):
    omega = model(f, *theta)
    return -0.5 * jnp.sum((omega - data) ** 2 / sigma**2)

grad_loglike = jax.grad(loglike)
```

Two components run outside jax. `SingleFieldPerturbations` calls SciPy, so a
model with it is not compiled and cannot be differentiated.
`FiniteTransitionKernel` calls C++ through `jax.pure_callback`: it traces under
`jit` but has no jax derivative.

## The jacobian

`model.jacobian(f, theta)` returns $\partial\Omega_{\rm GW}(f_i)/\partial\theta_j$
with shape `(len(f), len(theta))`:

```python
theta = [-2.5, -0.30103, -2.0]
jac = model.jacobian(f, theta)
```

![Parameter sensitivities](../assets/images/figures/adv_sensitivity_light.svg#only-light){ .example-fig }
![Parameter sensitivities](../assets/images/figures/adv_sensitivity_dark.svg#only-dark){ .example-fig }

The curves are $\partial\ln\Omega_{\rm GW}/\partial\theta$ for the
[Quickstart](../getting-started/quickstart.md) model.

Columns are computed by forward-mode automatic differentiation, except

- parameters listed in `nonsmooth_params` of the perturbations or the kernel
  (a sharp cutoff), which use central finite differences;
- every column, when the kernel is not differentiable
  (`FiniteTransitionKernel`).

`fd_params=` overrides which columns use finite differences. For a detector
noise $S_n(f)$, the Fisher matrix is
$F_{jk} = \sum_i \partial_j\Omega_i\,\partial_k\Omega_i / S_n(f_i)^2$.

## Speed

- The cost scales with the number of frequencies. Evaluate on a coarse
  `interp_grid` and interpolate to the data (see
  [How a model is built](model.md#evaluating-on-a-fixed-grid)).
- Fewer integration nodes are faster; check that the result does not move
  (see [Integration](integration.md#checking-convergence)).
- With `FiniteTransitionKernel` the C++ solve dominates the cost; its accuracy
  settings matter more than the integrator's.
