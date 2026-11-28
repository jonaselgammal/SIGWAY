r"""$\Omega_{\rm GW}$ from a binned $\mathcal{P}_\zeta$ with precomputed
coefficients.

[BinnedOmegaGW][sigway.binned.BinnedOmegaGW] is a complete model with the
interface of [OmegaGW][sigway.spectrum.OmegaGW]. It has no kernel and no
$(s, t)$ integral at call time; the coefficients are computed for radiation
domination.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import jit

from sigway.constants import Omega_radiation_h2_today, SM_CG_factor
from sigway.utils import interpolate_spectrum

jax.config.update("jax_enable_x64", True)

__all__ = ["BinnedOmegaGW"]

_TABLES = os.path.join(os.path.dirname(__file__), "data", "binned")
_SHIPPED = (10, 15, 20, 30, 40, 50, 100, 200)
_NORMS = {"RD": SM_CG_factor * Omega_radiation_h2_today, "CT": 1.0}


@jit
def _omega_table(C_mij, k_table, k, theta):
    """The quadratic form on the table grid, interpolated to ``k``."""
    A = 10.0**theta
    omega = jnp.einsum("mij,i,j->m", C_mij, A, A)
    out = interpolate_spectrum(k, k_table, omega, mode="loglog")
    return jnp.where((k >= k_table[0]) & (k <= k_table[-1]), out, 0.0)


class BinnedOmegaGW:
    r"""$\Omega_{\rm GW}$ from $\mathcal{P}_\zeta$ in logarithmic bins.

    $\mathcal{P}_\zeta$ is constant, $A_i$, in each bin
    $[p_i, p_{i+1})$, and

    $$\Omega_{\mathrm{GW}}(k_m) = \mathcal{N}
       \sum_{i,\,j} C_{mij}\, A_i A_j,$$

    with $C_{mij}$ precomputed for radiation domination on a grid $k_m$ and
    interpolated (log-log) to the requested frequencies. Outside that grid the
    model returns zero. The parameters are $\theta_i = \log_{10} A_i$, named
    ``A_0, A_1, ...``.

    Parameters
    ----------
    nbins : int
        Number of bins. Tables ship for 10, 15, 20, 30, 40, 50, 100 and 200.
        Ignored if ``path_to_C`` is given.
    norm : str, float or callable
        ``'RD'`` gives $\Omega_{\rm GW}h^2$ today, ``'CT'`` the energy fraction
        at production; a number or a callable ``norm(k)`` replaces
        $\mathcal{N}$.
    path_to_C : str, optional
        A coefficient table of your own, in the format of the shipped ones.

    Attributes
    ----------
    edges : jax.Array
        Lower bin edges $p_i$ in units of $k = 2\pi f$.
    k_table : jax.Array
        The grid $k_m$ the coefficients are tabulated on.
    C_mij : jax.Array
        The coefficients, shape ``(len(k_table), nbins, nbins)``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from sigway.binned import BinnedOmegaGW
    >>> model = BinnedOmegaGW(nbins=100)
    >>> theta = [-4.0] * len(model.parameter_names)
    >>> theta[50] = 0.0
    >>> omega = model(jnp.geomspace(2e-5, 1.0, 80), *theta)
    """

    def __init__(self, nbins=50, norm="RD", path_to_C=None):
        path = path_to_C or os.path.join(_TABLES, f"tabkpp{nbins}.txt")
        if not os.path.isfile(path):
            if path_to_C:
                raise FileNotFoundError(f"No coefficient table at {path}.")
            raise FileNotFoundError(
                f"No coefficient table for nbins={nbins}; tables ship for "
                f"nbins in {_SHIPPED}."
            )
        data = np.loadtxt(path)
        nk, nb = int(data[0]), int(data[1])
        self.nbins = nb
        self.k_table = jnp.asarray(data[2 : 2 + nk])
        self.edges = jnp.asarray(data[2 + nk : 2 + nk + nb])
        self.C_mij = jnp.asarray(data[2 + nk + nb :].reshape(nk, nb, nb))

        if callable(norm):
            self.norm = norm
        else:
            if isinstance(norm, str):
                if norm not in _NORMS:
                    raise ValueError(
                        f"Unknown norm {norm!r}; use 'RD', 'CT', a number or "
                        "a callable."
                    )
                norm = _NORMS[norm]
            value = float(norm)
            self.norm = lambda k: value

    @property
    def parameter_names(self):
        """``('A_0', ..., 'A_{n-1}')``, the $\\log_{10}$ bin amplitudes."""
        return tuple(f"A_{i}" for i in range(self.nbins))

    def __call__(self, f, *theta):
        r"""$\Omega_{\rm GW}(f)$ for the $\log_{10}$ bin amplitudes ``theta``.

        Parameters
        ----------
        f : array_like
            Frequencies in Hz.
        *theta : float
            $\theta_i = \log_{10} A_i$, one per bin.
        """
        k = 2.0 * jnp.pi * jnp.asarray(f)
        theta = jnp.asarray(theta, dtype=float)
        return self.norm(k) * _omega_table(self.C_mij, self.k_table, k, theta)

    def jacobian(self, f, theta):
        r"""$\partial\Omega_{\rm GW}(f_m)/\partial\theta_i$, shape
        ``(len(f), nbins)``, by forward-mode automatic differentiation."""
        return jax.jacfwd(lambda th: self(f, *th))(
            jnp.asarray(theta, dtype=float)
        )
