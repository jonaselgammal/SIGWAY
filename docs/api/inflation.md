# sigway.perturbations.inflation

Solve a model of inflation to get the primordial spectrum $\mathcal{P}_\zeta(k)$, rather
than writing it down by hand. The solvers are importable from
`sigway.perturbations`.

The equations are on [Theory: scalar perturbations](../theory/perturbations.md#single-field-inflation); usage is in the [guide](../guide/perturbations.md#single-field-inflation).

## Single-field inflation

::: sigway.perturbations.SingleFieldPerturbations
    options:
      heading_level: 3

## Options and errors

::: sigway.perturbations.SolverOptions
    options:
      heading_level: 3
::: sigway.perturbations.ConsistencyError
    options:
      heading_level: 3

## Wavenumber, e-folds and Hubble rate

Shared by the solvers in `sigway.perturbations.inflation.common`.

::: sigway.perturbations.inflation.common.wavenumber_from_efolds_si_units
    options:
      heading_level: 3
::: sigway.perturbations.inflation.common.efolds_from_wavenumber_si_units
    options:
      heading_level: 3
::: sigway.perturbations.inflation.common.H_from_wavenumber
    options:
      heading_level: 3
