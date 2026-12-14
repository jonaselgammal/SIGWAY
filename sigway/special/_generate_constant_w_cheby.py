"""Generate the Chebyshev approximation of the constant-w Legendre terms.

The constant equation-of-state kernel (``sigway.kernels.ConstantWKernel``) needs

    G(b, y) = |1 - y^2|^b * term(b, y),
    term  = PplusP(b,|y|) + 4/pi^2 (QplusQ(b,|y|) + QLplusQL(b,|y|)),

with b = (1 - 3w)/(1 + 3w) and y the kernel argument. ``term`` is built from the
associated Legendre functions; evaluating it directly through the hypergeometric
series (sigway.special.legendre_series) is exact but, because of the lockstep
``while_loop``,
prohibitively slow on a full integration grid (~seconds/call). The interpolation
table used previously is 160 MB and has noisy (piecewise-linear) gradients.

Instead we fit ``log G`` with a 2D Chebyshev interpolant -- evaluated at run
time with a Clenshaw recurrence (O(order) per point, no while_loop) giving ms
speed, smooth/spectral gradients and a ~KB coefficient file. The ``|1-y^2|^b``
prefactor (in the kernel normalisation) tames the y=1 log-divergence; we
branch-split at y=1 and use a ``log|1-y|`` coordinate to linearise the
b-dependent ``|1-y|^{2b}`` cusp.

For ``|y| < Y_SPLIT`` we fit ``G`` itself in ``(b, y^2)``. ``G`` vanishes at
``b = 0, y = 0`` (the zero of the radiation kernel at u^2 + v^2 = 3), so
``log G`` is singular there and a polynomial in b cannot follow it: a single
``log G`` fit over all of ``|y| < 1`` was off by up to 15% for |y| < 0.03.

Ground truth comes from the native series itself, evaluated only at the few
hundred fit nodes with a high iteration count (exact to ~1e-13; cross-checked
against mpmath near the boundary).
Output: sigway/special/data/w_kernel_cheby.npz.

Run:  python scripts/generate_w_kernel_cheby.py
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

# Domain --------------------------------------------------------------------
B_MIN, B_MAX = -0.5, 1.0  # b for w in (0, 1):  b = (1-3w)/(1+3w)
DELTA = 1e-4  # closest node to y=1 (|1-y| = DELTA); within this, norm
# suppresses the contribution and the integrator effectively never samples
YMAX = 1e6  # largest |y| covered on the y>1 branch
# Chebyshev orders (number of coefficients) per axis, per branch.
Y_SPLIT = 0.5  # |y| below this: G in (b, y^2), above: log G in log|1-y|
NB_I, NY_I = 24, 10  # |y| < Y_SPLIT
NB_A, NY_A = 24, 50  # Y_SPLIT < |y| < 1
NB_B, NY_B = 16, 40  # y>1 branch
HItol, HImax = 1e-16, 60000  # high-precision series settings for ground truth


# High-precision native series (parametrised tol/max_iter) ------------------
def _gamma(x):
    return jnp.exp(gammaln(x))


def _hyp2f1(a, b, c, z, tol=HItol, max_iter=HImax):
    a, b, c, z = jnp.broadcast_arrays(*(jnp.asarray(v) for v in (a, b, c, z)))

    def cond(v):
        n, term, _, _ = v
        return jnp.logical_and(jnp.any(jnp.abs(term) > tol), n < max_iter)

    def body(v):
        n, term, s, z = v
        term = term * (a + n) * (b + n) / ((c + n) * (n + 1)) * z
        return (n + 1, term, s + term, z)

    n, term, s, z = lax.while_loop(
        cond, body, (jnp.array(0), jnp.ones_like(z), jnp.ones_like(z), z)
    )
    return jnp.where(jnp.abs(z) < 1.0, s, jnp.nan)


def _hn(a, b, c, z):
    return _hyp2f1(a, b, c, z) / _gamma(c)


def _P(mu, nu, z):
    hyp = _hn(nu + 1, -nu, -mu + 1, (1 - z) / 2)
    reg = ((1 + z) / (1 - z)) ** (mu / 2) * hyp
    lim = (
        (-1) ** mu
        * _gamma(nu + mu + 1)
        / (2**mu * _gamma(nu - mu + 1))
        * (1 - z**2) ** (mu / 2)
        * _hn(nu + mu + 1, mu - nu, mu + 1, (1 - z) / 2)
    )
    ic = jnp.abs(mu - jnp.round(mu)) < 1e-10
    return jnp.where(ic & (mu >= 0), lim, reg)


def _Q(mu, nu, z):
    h1 = _hn(nu + 1.0, -nu, 1.0 - mu, (1.0 - z) / 2.0)
    h2 = _hn(nu + 1.0, -nu, mu + 1.0, (1.0 - z) / 2.0)
    co = jnp.pi / (2 * jnp.sin(jnp.pi * mu))
    t1 = jnp.cos(jnp.pi * mu) * ((1 + z) / (1 - z)) ** (mu / 2) * h1
    t2 = (
        ((1 - z) / (1 + z)) ** (mu / 2)
        * _gamma(nu + mu + 1)
        / _gamma(nu - mu + 1)
        * h2
    )
    reg = co * (t1 - t2)
    w1 = (
        2**mu
        * _gamma((nu + mu + 1) / 2)
        / _gamma((nu - mu) / 2 + 1)
        * (1 - z**2) ** (-mu / 2)
        * _hn(-(nu + mu) / 2, (nu - mu + 1) / 2, 0.5, z**2)
    )
    w2 = (
        2**mu
        * _gamma((nu + mu) / 2 + 1)
        / _gamma((nu - mu + 1) / 2)
        * z
        * (1 - z**2) ** (-mu / 2)
        * _hn(0.5 - (nu + mu) / 2, (nu - mu) / 2 + 1, 1.5, z**2)
    )
    lim = -0.5 * jnp.pi * jnp.sin(0.5 * (mu + nu) * jnp.pi) * w1 + (
        0.5 * jnp.pi * jnp.cos(0.5 * (mu + nu) * jnp.pi) * w2
    )
    ic = jnp.abs(mu - jnp.round(mu)) < 1e-10
    return jnp.where(ic, lim, reg)


def _QL(mu, nu, z):
    hyp = _hn((nu + mu) / 2 + 1, (nu + mu + 1) / 2, nu + 1.5, 1 / z**2)
    num = jnp.pi**0.5 * (z**2 - 1) ** (mu / 2) * _gamma(nu + mu + 1)
    den = 2 ** (nu + 1) * z ** (nu + mu + 1)
    return (num / den) * hyp / _gamma(nu + mu + 1)


def term_lt1(b, ay):
    """term for |y| < 1 (Ferrer P, Q)."""
    pp = (_P(-b, b, ay) + (b + 2) / (b + 1) * _P(-b, b + 2, ay)) ** 2
    qq = (_Q(-b, b, ay) + (b + 2) / (b + 1) * _Q(-b, b + 2, ay)) ** 2
    return pp + 4 / jnp.pi**2 * qq


def term_gt1(b, ay):
    """term for |y| > 1 (Olver QL)."""
    ll = (_QL(-b, b, ay) + 2 * (b + 2) / (b + 1) * _QL(-b, b + 2, ay)) ** 2
    return 4 / jnp.pi**2 * ll


# Chebyshev machinery (numpy, offline) --------------------------------------
def cgl_nodes(n):
    """Chebyshev-Gauss-Lobatto nodes in [-1, 1] (n points)."""
    return np.cos(np.pi * np.arange(n) / (n - 1))


def cheb_coeffs_2d(F):
    """2D Chebyshev coefficients interpolating F sampled at CGL nodes.

    F has shape (nb, ny) with F[i, j] = f(x_i, x_j), x = cgl_nodes.
    Uses the type-I DCT along each axis.
    """

    def coeffs_1d(vals, axis):
        n = vals.shape[axis]
        v = np.swapaxes(vals, 0, axis)
        # extend to a length 2(n-1) cosine series and FFT
        ext = np.concatenate([v, v[-2:0:-1]], axis=0)
        c = np.fft.rfft(ext, axis=0).real / (n - 1)
        c[0] *= 0.5
        c[-1] *= 0.5
        return np.swapaxes(c, 0, axis)

    return coeffs_1d(coeffs_1d(F, 0), 1)


def cheb_eval_2d(C, xb, xy):
    """Evaluate the 2D Chebyshev series at (xb, xy) in [-1,1] (numpy check)."""
    Tb = np.cos(np.outer(np.arccos(np.clip(xb, -1, 1)), np.arange(C.shape[0])))
    Ty = np.cos(np.outer(np.arccos(np.clip(xy, -1, 1)), np.arange(C.shape[1])))
    return np.einsum("ip,iq,pq->i", Tb, Ty, C)


def _b_to_x(b):
    return 2 * (b - B_MIN) / (B_MAX - B_MIN) - 1


def _x_to_b(x):
    return B_MIN + (x + 1) / 2 * (B_MAX - B_MIN)


# coordinate for each branch: xi = normalised log|1-y|
# Y_SPLIT<y<1: |1-y| in [DELTA, 1-Y_SPLIT]
_LA_LO, _LA_HI = np.log(DELTA), np.log(1.0 - Y_SPLIT)
_LB_LO, _LB_HI = np.log(DELTA), np.log(
    YMAX - 1.0
)  # y>1: |y-1| in [DELTA, YMAX]


def _ylt1_to_x(ay):
    return 2 * (np.log(1 - ay) - _LA_LO) / (_LA_HI - _LA_LO) - 1


def _ygt1_to_x(ay):
    return 2 * (np.log(ay - 1) - _LB_LO) / (_LB_HI - _LB_LO) - 1


def _x_to_ylt1(x):
    return 1 - np.exp(_LA_LO + (x + 1) / 2 * (_LA_HI - _LA_LO))


def _x_to_ygt1(x):
    return 1 + np.exp(_LB_LO + (x + 1) / 2 * (_LB_HI - _LB_LO))


def _x_to_yin(x):
    return Y_SPLIT * np.sqrt((x + 1) / 2)


def _G_lt1(bb, ay):
    t = np.array(term_lt1(jnp.array(bb), jnp.array(ay)))
    return (1 - ay**2) ** bb * t


def _logG_lt1(bb, ay):
    return np.log(_G_lt1(bb, ay))


def _logG_gt1(bb, ay):
    t = np.array(term_gt1(jnp.array(bb), jnp.array(ay)))
    return np.log((ay**2 - 1) ** bb * t)


def build_branch(nb, ny, x_to_y, logG):
    xb, xy = cgl_nodes(nb), cgl_nodes(ny)
    B = _x_to_b(xb)
    Y = x_to_y(xy)
    BB, YY = np.meshgrid(B, Y, indexing="ij")
    F = logG(BB.ravel(), YY.ravel()).reshape(nb, ny)
    return cheb_coeffs_2d(F)


def validate_inner(C):
    """Absolute error of the inner block; G is O(1) there and has a zero."""
    bden = np.linspace(B_MIN + 1e-3, B_MAX - 1e-3, 60)
    xden = np.linspace(-1, 1, 400)
    yden = _x_to_yin(xden)
    errs = []
    for b in bden:
        ref = _G_lt1(np.full_like(yden, b), yden)
        got = cheb_eval_2d(C, np.full_like(xden, _b_to_x(b)), xden)
        errs.append(np.abs(got - ref))
    print(f"  |y|<{Y_SPLIT}: coeffs {C.shape} -> max abserr {np.max(errs):.2e}")
    return np.max(errs)


def validate(C, x_to_y, y_to_x, logG, label):
    # dense off-node grid
    bden = np.linspace(B_MIN + 1e-3, B_MAX - 1e-3, 60)
    xden = np.linspace(-1, 1, 400)
    yden = x_to_y(xden)
    rels = []
    for b in bden:
        ref = logG(np.full_like(yden, b), yden)
        got = cheb_eval_2d(C, np.full_like(xden, _b_to_x(b)), xden)
        rels.append(np.abs(np.expm1(got - ref)))
    rels = np.array(rels)
    print(
        f"  {label}: coeffs {C.shape} -> max relerr {np.nanmax(rels):.2e}"
        f"  median {np.nanmedian(rels):.2e}  99pct "
        f"{np.nanpercentile(rels, 99):.2e}"
    )
    return np.nanmax(rels)


def main():
    print("Building |y|<Y_SPLIT block (Ferrer P, Q)...")
    Ci = build_branch(NB_I, NY_I, _x_to_yin, _G_lt1)
    validate_inner(Ci)
    print("Building Y_SPLIT<y<1 branch (Ferrer P, Q)...")
    Ca = build_branch(NB_A, NY_A, _x_to_ylt1, _logG_lt1)
    validate(Ca, _x_to_ylt1, _ylt1_to_x, _logG_lt1, "y<1")
    print("Building y>1 branch (Olver QL)...")
    Cb = build_branch(NB_B, NY_B, _x_to_ygt1, _logG_gt1)
    validate(Cb, _x_to_ygt1, _ygt1_to_x, _logG_gt1, "y>1")

    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "w_kernel_cheby.npz")
    np.savez(
        out,
        coeffs_in=Ci,
        y_split=Y_SPLIT,
        coeffs_lt1=Ca,
        coeffs_gt1=Cb,
        b_min=B_MIN,
        b_max=B_MAX,
        delta=DELTA,
        ymax=YMAX,
        la_lo=_LA_LO,
        la_hi=_LA_HI,
        lb_lo=_LB_LO,
        lb_hi=_LB_HI,
    )
    print(f"Saved {out}  ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    main()
