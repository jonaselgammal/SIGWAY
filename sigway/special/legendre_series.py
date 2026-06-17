"""Associated Legendre functions (Ferrer P/Q, Olver QL) in native JAX.

Used by the constant equation-of-state kernel (``ConstantWKernel``).
Implemented through the Gauss hypergeometric series so they are jit-able and
differentiable -- no precomputed table (cf. the jax.scipy.special.sici migration
for the eMD kernel). Ported verbatim from the sigw-binner-kernels reference and
validated against scipy in the tests.
"""

import jax
import jax.numpy as jnp
from jax import jit, lax
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)


# Numerically stable gamma function in jax
def gamma_jax(x):
    return jnp.exp(gammaln(x))


# Gauss' hypergeometric series in jax
@jit
def hyp2f1_jax(a, b, c, z, tol=1e-15, max_iter=5000):
    """
    Gauss' hypergeometric function 2F1(a, b; c; z) via the series, in a
    JAX-compatible way. Converges for |z| < 1; returns NaN for |z| >= 1.
    """
    a, b, c, z = jnp.broadcast_arrays(
        jnp.asarray(a), jnp.asarray(b), jnp.asarray(c), jnp.asarray(z)
    )

    def cond_fun(val):
        n, term, sum_, z = val
        # Keep iterating while abs(term) > tol and n < max_iter
        return jnp.logical_and(jnp.any(jnp.abs(term) > tol), n < max_iter)

    def body_fun(val):
        n, term, sum_, z = val
        term = term * (a + n) * (b + n) / ((c + n) * (n + 1)) * z
        sum_ = sum_ + term
        return (n + 1, term, sum_, z)

    # Initialize carry with shape matching z_array
    n0 = jnp.array(0)
    term0 = jnp.ones_like(z)
    sum0 = jnp.ones_like(z)
    init_val = (n0, term0, sum0, z)

    n, term, sum_, z = lax.while_loop(cond_fun, body_fun, init_val)

    valid_mask = jnp.abs(z) < 1.0
    result = jnp.where(valid_mask, sum_, jnp.nan)

    return result


# Normalised Gauss' hypergeometric function in jax
@jit
def hyp2f1_norm(a, b, c, z):
    """
    Normalisd Hypergeometric function: F(a, b; c; x) / Gamma(c)
    c must not be a non-positive integer.
    """

    return hyp2f1_jax(a, b, c, z) / gamma_jax(c)


# Jax implementations of Ferrer's functions P, Q and Olver's QL.


@jit
def P_jax(mu, nu, z):
    """
    Ferrer associated Legendre function of the first kind, P_nu^mu(x), |x|<1
    Exists for all values of mu and nu where mu and nu are real.
    When mu is 0,1,2,3,...m the result is replaced by its limiting value.
    """
    hyp = hyp2f1_norm(nu + 1, -nu, -mu + 1, (1 - z) / 2)

    regular_result = ((1 + z) / (1 - z)) ** (mu / 2) * hyp
    limiting_result = (
        (-1) ** mu
        * gamma_jax(nu + mu + 1)
        / (2**mu * gamma_jax(nu - mu + 1))
        * (1 - z**2) ** (mu / 2)
        * hyp2f1_norm(nu + mu + 1, mu - nu, mu + 1, 1 / 2 * (1 - z))
    )

    # mu = jnp.asarray(z)
    nearest_int = jnp.round(mu)
    is_close = jnp.abs(mu - nearest_int) < 1e-10
    result = jnp.where((is_close) & (mu >= 0), limiting_result, regular_result)

    return result


@jit
def PplusP_jax(b, y):
    """
    (P^-b_b(y) + b+2/b+1 P^-b_b+2(y))^2
    """
    return (P_jax(-b, b, y) + (b + 2) / (b + 1) * P_jax(-b, b + 2, y)) ** 2.0


########################


@jit
def Q_jax(mu, nu, z):
    """
    Ferrer associated Legendre function of the second kind, Q_nu^mu(x), |x|<1.
    Exists for all values of mu and nu real, and mu + nu != -1, -2, -3, ...
    If mu is an integer, the result is replaced by its limiting value.
    """
    hyp1 = hyp2f1_norm(nu + 1.0, -nu, 1.0 - mu, (1.0 - z) / 2.0)
    hyp2 = hyp2f1_norm(nu + 1.0, -nu, mu + 1.0, (1.0 - z) / 2.0)

    coeff = jnp.pi / (2 * jnp.sin(jnp.pi * mu))
    term1 = jnp.cos(jnp.pi * mu) * ((1 + z) / (1 - z)) ** (mu / 2) * hyp1
    term2 = (
        ((1 - z) / (1 + z)) ** (mu / 2)
        * gamma_jax(nu + mu + 1)
        / gamma_jax(nu - mu + 1)
        * hyp2
    )
    regular_result = coeff * (term1 - term2)

    # if mu is an integer
    w1 = (
        2**mu
        * gamma_jax(1 / 2 * (nu + mu + 1))
        / gamma_jax(1 / 2 * (nu - mu) + 1)
        * (1 - z**2) ** (-mu / 2)
        * hyp2f1_norm(-1 / 2 * (nu + mu), 1 / 2 * (nu - mu + 1), 1 / 2, z**2)
    )
    w2 = (
        2**mu
        * gamma_jax(1 / 2 * (nu + mu) + 1)
        / gamma_jax(1 / 2 * (nu - mu + 1))
        * z
        * (1 - z**2) ** (-mu / 2)
        * hyp2f1_norm(
            1 / 2 - 1 / 2 * (nu + mu), 1 / 2 * (nu - mu) + 1, 3 / 2, z**2
        )
    )
    limiting_result = (
        -1 / 2 * jnp.pi * jnp.sin(1 / 2 * (mu + nu) * jnp.pi) * w1
        + 1 / 2 * jnp.pi * jnp.cos(1 / 2 * (mu + nu) * jnp.pi) * w2
    )

    mu = jnp.asarray(mu)
    nearest_int = jnp.round(mu)
    is_close = jnp.abs(mu - nearest_int) < 1e-10
    result = jnp.where(is_close, limiting_result, regular_result)

    return result


@jit
def QplusQ_jax(b, y):
    """
    (Q^-b_b(y) + b+2/b+1 Q^-b_b+2(y))^2
    """
    return (Q_jax(-b, b, y) + (b + 2) / (b + 1) * Q_jax(-b, b + 2, y)) ** 2.0


########################


@jit
def QL_jax(mu, nu, z):
    """Olver's Legendre function QL_nu^mu(x) for x > 1
    Exists when mu is not an integer, and mu + nu != -1, -2, -3, ...
    When mu is 0,1,2,3,...m the result is replaced by its limiting value.
    """
    hyp = hyp2f1_norm(
        (nu + mu) / 2 + 1, (nu + mu + 1) / 2, nu + 3 / 2, 1 / z**2
    )
    numerator = (
        jnp.pi ** (1 / 2) * (z**2 - 1) ** (mu / 2) * gamma_jax(nu + mu + 1)
    )
    denominator = 2 ** (nu + 1) * z ** (nu + mu + 1)  # * gamma_jax(nu + 3/2)
    result = (numerator / denominator) * hyp
    return result / gamma_jax(nu + mu + 1)  # real valued


@jit
def QLplusQL_jax(b, y):
    """
    (QL^-b_b(y) + 2* b+2/b+1 QL^-b_b+2(y))^2
    """
    return (
        QL_jax(-b, b, y) + 2 * (b + 2) / (b + 1) * QL_jax(-b, b + 2, y)
    ) ** 2.0
