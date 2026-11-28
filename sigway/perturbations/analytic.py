"""A closed-form primordial spectrum."""

from sigway.perturbations.base import ScalarPerturbations


class AnalyticPerturbations(ScalarPerturbations):
    r"""Closed-form primordial power spectrum $\mathcal{P}_\zeta(k,\theta)$.

    The lightest-weight way to define a spectrum model: supply any function
    ``func(k, *params)`` that computes $\mathcal{P}_\zeta$ analytically
    together with the ordered names of its free parameters.  The result is
    a fully compliant
    [ScalarPerturbations][sigway.perturbations.ScalarPerturbations] object
    that can be evaluated inside the compiled, differentiable code path,
    provided ``func`` itself uses JAX-compatible operations
    (e.g. ``jax.numpy``).

    Parameters
    ----------
    func : callable
        A function with signature ``func(k, *params) -> array_like``
        returning $\mathcal{P}_\zeta$ at wavenumber $k$ for parameters
        $\theta$.  Use ``jax.numpy`` operations to keep the spectrum
        differentiable and fast.
    param_names : tuple of str, optional
        Ordered names of the free parameters expected by ``func``, e.g.
        ``("logAs", "logks", "sigma")``.  Defaults to an empty tuple.
    nonsmooth_params : tuple of str, optional
        Parameters in ``param_names`` that enter a sharp feature in the
        spectrum (e.g. a hard cutoff $k_{\max}$ via a Heaviside step), for
        which automatic differentiation does not give a meaningful slope.
        [OmegaGW][sigway.spectrum.OmegaGW] falls back to central finite
        differences for these.  Defaults to an empty tuple.

    Attributes
    ----------
    func : callable
        The wrapped callable as supplied at construction time.
    param_names : tuple of str
        Ordered parameter names.
    nonsmooth_params : tuple of str
        Parameters requiring finite-difference derivatives.

    Examples
    --------
    Wrap a log-normal peak in $\mathcal{P}_\zeta(k)$:

    >>> import jax.numpy as jnp
    >>> from sigway.perturbations import AnalyticPerturbations
    >>> def pz(k, logAs, logks):
    ...     return 10.0**logAs * jnp.exp(-0.5*(jnp.log(k/10**logks)/0.3)**2)
    >>> perts = AnalyticPerturbations(pz, ("logAs", "logks"))

    If the spectrum has a hard ultraviolet cutoff $k_{\max}$ whose
    derivative must be estimated by finite differences, declare it via
    ``nonsmooth_params``:

    >>> perts_cut = AnalyticPerturbations(pz, ("logAs", "kmax"),
    ...                                   nonsmooth_params=("kmax",))
    """

    def __init__(self, func, param_names=(), nonsmooth_params=()):
        self.func = func
        self.param_names = tuple(param_names)
        self.nonsmooth_params = tuple(nonsmooth_params)

    def __call__(self, k, *params):
        r"""Evaluate the wrapped callable at wavenumber $k$.

        Parameters
        ----------
        k : array_like
            Comoving wavenumber(s) $k$ at which to evaluate $\mathcal{P}_\zeta$.
        *params : float
            Model parameters $\theta$ in the order given by ``param_names``,
            forwarded directly to ``func``.

        Returns
        -------
        array_like
            $\mathcal{P}_\zeta(k,\theta)$ as returned by ``func``.
        """
        return self.func(k, *params)
