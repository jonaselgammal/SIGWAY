"""The interface every primordial spectrum implements."""


class ScalarPerturbations:
    r"""Abstract base class for the primordial curvature power spectrum
    $\mathcal{P}_\zeta(k)$.

    Every spectrum model in SIGWAY inherits from this class and implements
    ``__call__(k, *params)`` to return $\mathcal{P}_\zeta$ evaluated at
    wavenumber $k$ for a given set of model parameters $\theta$.  The class
    attributes below form the contract that
    [OmegaGW][sigway.spectrum.OmegaGW] and the gravitational-wave integrator
    rely on.

    Attributes
    ----------
    param_names : tuple of str
        Ordered names of the free model parameters $\theta$ passed as
        ``*params`` to ``__call__`` and ``prepare``.  The order must be
        consistent with the parameter vector used for inference.  For
        example, ``("logAs", "logks")`` means the first positional argument
        after $k$ is the log-amplitude and the second is the log-peak scale.
    jittable : bool
        Whether $\mathcal{P}_\zeta(k,\theta)$ can be evaluated inside the
        compiled, differentiable code path (JAX).  Analytic spectra set this
        to ``True``.  The Mukhanov-Sasaki solver sets it to ``False``
        because it calls SciPy ODE routines internally and must therefore be
        run separately, before the main integration.
    nonsmooth_params : tuple of str
        Subset of ``param_names`` whose partial derivatives cannot be
        obtained by automatic differentiation.  This arises when a parameter
        enters a sharp feature — for example, a hard ultraviolet cutoff
        $k_{\max}$ implemented as a Heaviside step function, or a parameter
        that sets an integration limit.  At a discontinuity, automatic
        differentiation returns zero or ``nan`` rather than the correct
        finite-difference slope.  [OmegaGW][sigway.spectrum.OmegaGW] uses
        central finite differences for these parameters when building the
        Jacobian.  Leave as an empty tuple if all parameters enter the
        spectrum smoothly.
    """

    param_names = ()
    # Analytic spectra can be evaluated inside the compiled, differentiable
    # code path; the Mukhanov-Sasaki solver cannot (it calls SciPy ODE
    # routines internally), so it is run separately before the main
    # integration.
    jittable = True
    # Parameters that enter a sharp feature (step function, hard cutoff
    # k_max, etc.) need finite differences for their derivatives;
    # OmegaGW.jacobian uses central differences for these.
    nonsmooth_params = ()

    def __call__(self, k, *params):
        r"""Evaluate $\mathcal{P}_\zeta$ at wavenumber $k$.

        Parameters
        ----------
        k : array_like
            Comoving wavenumber(s) $k$, in the units used throughout the model
            ($\mathrm{s}^{-1}$), at which to evaluate the primordial power
            spectrum.
        *params : float
            Model parameters $\theta$ in the order given by ``param_names``.

        Returns
        -------
        array_like
            $\mathcal{P}_\zeta(k,\theta)$ evaluated at the supplied $k$.

        Raises
        ------
        NotImplementedError
            Always — concrete subclasses must override this method.
        """
        raise NotImplementedError

    def prepare(self, kint, *params):
        r"""Return a single-argument $\mathcal{P}_\zeta(k)$ with parameters
        fixed.

        The gravitational-wave integrator calls this once before evaluating
        $\mathcal{P}_\zeta$ on its dense $(k u,\, k v)$ grid.  The default
        implementation simply closes over ``__call__`` with the given
        ``params``.
        [SingleFieldPerturbations][sigway.perturbations.SingleFieldPerturbations]
        overrides this to solve the Mukhanov-Sasaki equation once on
        ``kint`` and return a fast spline interpolant, avoiding a full ODE
        solve at every grid point.

        Parameters
        ----------
        kint : array_like
            Wavenumber grid on which the integrator will sample
            $\mathcal{P}_\zeta$.  Forwarded to the Mukhanov-Sasaki solver
            when overridden; ignored by the default analytic implementation.
        *params : float
            Model parameters $\theta$ in the order given by ``param_names``.

        Returns
        -------
        callable
            A single-argument function ``f(k)`` returning $\mathcal{P}_\zeta(k)$
            with $\theta$ already applied.
        """
        return lambda k: self(k, *params)
