"""Fisher forecast for the gradual eMD->RD SIGW signal with LISA.

Builds on the Fisher module in ``~/Documents/DDPC/Codes/Fisher_code.py`` (LISA
noise, foregrounds, SNR, PLS, the Fisher matrix and the corner plot) and adds
what this run needs on top:

* `SIGWFisher`  — subclass that fixes the Gaussian-prior term (see below) and
  keeps a handle on the signal-parameter block of the covariance;
* `plot_injection`      — injected signal vs the LISA PLS and per-channel noise;
* `plot_corner`         — Fisher ellipses (inherited, thin wrapper for labels);
* `plot_reconstruction` — posterior-predictive bands on Omega_GW(f).

Prior term
----------
The upstream `Fisher.compute_fisher` adds priors as ``fisher += 1/norms``, with
``norms`` a length-n *vector*. That broadcasts across rows: it adds ``1/sigma_j``
to every element of column j, which both uses the wrong power of sigma and makes
the matrix asymmetric. A Gaussian prior contributes ``diag(1/sigma_j**2)``.
`SIGWFisher.compute_fisher` overrides this. Set ``fix_prior=False`` to reproduce
the upstream behaviour instead.

Posterior predictive
--------------------
Within the Fisher approximation the posterior is Gaussian, so the induced
distribution on the *spectrum* follows by linear propagation:

    Omega(theta) ~= Omega(theta_0) + sum_i dOmega/dtheta_i (theta_i - theta_0_i)
    sigma_Omega(f)^2 = sum_ij d_i Omega(f) C_ij d_j Omega(f)

with ``C`` the (marginalised) signal-parameter covariance. That reuses the
derivatives the Fisher already computed, so the bands are free. Because it is a
linearisation it can dip below zero far from the peak; `plot_reconstruction`
therefore also supports re-evaluating the *exact* template on a handful of
posterior draws (``n_exact``) as an overlay, at ~10 s per draw.
"""

import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------- #
#  Import the upstream Fisher module
# ---------------------------------------------------------------------- #

DEFAULT_DDPC_CODES = os.path.expanduser("~/Documents/DDPC/Codes")

# Julian year in seconds, matching sgwb_common.bin_constants.
YEAR_S = 365.25 * 24 * 3600.0


def parse_obs_time(value):
    """Observation time -> seconds. Accepts 4.0, '4.y', '4y', or '1.2e8'."""
    if not isinstance(value, str):
        return float(value)
    v = value.strip().lower().rstrip("s")
    if v.endswith("y"):
        return float(v[:-1].rstrip(".") or "0") * YEAR_S
    return float(v)


def load_upstream_fisher(path=None):
    """Import `Fisher` / `Signal_model` from the DDPC Fisher module."""
    path = os.path.expanduser(path or DEFAULT_DDPC_CODES)
    if not os.path.isfile(os.path.join(path, "Fisher_code.py")):
        raise FileNotFoundError(
            f"Fisher_code.py not found in {path!r}. Point `fisher_code_path` "
            "in the YAML at the directory holding the DDPC Fisher module."
        )
    if path not in sys.path:
        sys.path.insert(0, path)
    import Fisher_code

    return Fisher_code


# ---------------------------------------------------------------------- #
#  Fisher subclass
# ---------------------------------------------------------------------- #

def make_fisher_class(path=None):
    """Build `SIGWFisher` against the upstream module found at `path`."""
    Fisher_code = load_upstream_fisher(path)

    class SIGWFisher(Fisher_code.Fisher):
        """Upstream Fisher with a corrected Gaussian-prior term."""

        fix_prior = True

        def _set_lisa_parameters(self, lisa_parameters, verbose=False):
            # Upstream takes obs_time as a bare number of seconds, but its own
            # YAML documents the "4.y" form. Parse it here so the config file
            # stays in the documented format.
            lisa_parameters = dict(lisa_parameters)
            ot = lisa_parameters.get("obs_time", None)
            if isinstance(ot, str):
                lisa_parameters["obs_time"] = parse_obs_time(ot)
            return super()._set_lisa_parameters(lisa_parameters, verbose=verbose)

        def compute_fisher(self, freq=None, signals_params={},
                           noise_params={}, verbose=False, warn=True):
            # Upstream, with priors switched off (all norms -> inf) so the
            # broadcasting bug cannot fire; we add the prior ourselves.
            saved = {}
            if self.fix_prior:
                for name, model in self._iter_models():
                    saved[name] = list(model.parameter_norm)
                    model.parameter_norm = [np.inf] * len(model.parameter_norm)
            try:
                fisher = super().compute_fisher(
                    freq=freq, signals_params=signals_params,
                    noise_params=noise_params, verbose=verbose, warn=warn,
                )
            finally:
                if self.fix_prior:
                    for name, model in self._iter_models():
                        model.parameter_norm = saved[name]

            if self.fix_prior:
                norms = np.asarray(self._get_all_norms(), dtype=float)
                fisher = fisher + np.diag(1.0 / norms**2)
            return fisher

        def _iter_models(self):
            for name, m in self.signal_models.items():
                yield name, m
            yield "__noise__", self.noise_model

        # -------------------------------------------------------------- #

        def covariance(self, fisher):
            """Full parameter covariance (Fisher inverse), with a check."""
            cond = np.linalg.cond(fisher)
            cov = np.linalg.inv(fisher)
            if not np.all(np.isfinite(cov)):
                raise np.linalg.LinAlgError("Fisher inverse is not finite")
            neg = np.diag(cov) <= 0
            if neg.any():
                bad = [self._get_all_names()[i] for i in np.where(neg)[0]]
                raise np.linalg.LinAlgError(
                    f"non-positive variance for {bad}; Fisher is not "
                    f"positive definite (cond={cond:.3e})"
                )
            return cov

        def parameter_block(self, matrix, names):
            """Sub-matrix of `matrix` for the named parameters."""
            allnames = self._get_all_names()
            idx = [allnames.index(n) for n in names]
            return matrix[np.ix_(idx, idx)]

        def summary(self, fisher, cov=None):
            """Per-parameter fiducial value, 1-sigma error and relative error."""
            cov = self.covariance(fisher) if cov is None else cov
            names = self._get_all_names()
            labels = self._get_all_labels()
            vals = self._get_all_vals()
            rows = []
            for i, n in enumerate(names):
                sig = float(np.sqrt(cov[i, i]))
                v = float(vals[i])
                rows.append({
                    "name": n, "label": labels[i], "value": v,
                    "sigma": sig,
                    "relative": abs(sig / v) if v != 0 else np.inf,
                })
            return rows

    return SIGWFisher


# ---------------------------------------------------------------------- #
#  Plots
# ---------------------------------------------------------------------- #

def _pc():
    """'%' escaped for whichever text backend matplotlib is currently using.

    Under usetex a bare '%' starts a LaTeX comment and eats the rest of the
    label; under mathtext a backslash-% renders literally. So it has to be
    decided at draw time, not hard-coded.
    """
    return r"\%" if plt.rcParams.get("text.usetex", False) else "%"


def plot_corner(fish, fisher, parameters=None, marginal=True):
    """Fisher corner plot, correctly marginalised over parameters left out.

    The upstream `Fisher.plot_corner` selects a subset by slicing the **Fisher
    matrix** and handing the sub-block to `corner_plot` / `fisher_ellipse`.
    Those two do invert what they are given and marginalise within it — but
    everything outside the sub-block has already been dropped, which *fixes*
    those parameters rather than marginalising over them. The result is
    conditional contours, tighter than the quoted 1-sigma errors (which come
    from inverting the full matrix).

    With ``marginal=True`` the subset is taken from the **covariance** and
    inverted back, so the contours match the errors in the summary table. For
    the full parameter set the two agree identically.
    """
    from sgwb_common.plotting_functions import corner_plot
    from sgwb_likelihood.statistical_tools import fisher_ellipse

    names = fish._get_all_names()
    labels = fish._get_all_labels()
    values = fish._get_all_vals()
    if parameters is None:
        parameters = names
    idx = [names.index(p) for p in parameters]

    if marginal:
        cov = np.linalg.inv(fisher)
        sub = np.linalg.inv(cov[np.ix_(idx, idx)])
    else:
        sub = fisher[np.ix_(idx, idx)]

    sel_names = [names[i] for i in idx]
    sel_labels = _disambiguate(sel_names, [labels[i] for i in idx])
    sel_values = [values[i] for i in idx]

    corner_plot(dict(zip(sel_names, sel_labels)), sel_values, sub,
                fisher_ellipse)
    fig = plt.gcf()
    _polish_corner(fig, len(idx), sel_values, np.sqrt(np.diag(
        np.linalg.inv(sub))))
    return fig


def _disambiguate(names, labels):
    """Make repeated LaTeX labels unique.

    The galactic and extragalactic foregrounds both ship
    ``$\\log_{10}(h^2\\Omega_*)$``, which is unreadable on a shared corner
    plot. Tag repeats with the parameter name so the panels can be told apart.
    """
    out = list(labels)
    for i, lab in enumerate(labels):
        if labels.count(lab) <= 1:
            continue
        clash = [names[j] for j, l in enumerate(labels) if l == lab]
        stem = names[i].replace("log_", "")
        # shortest prefix that separates this one from the others it clashes
        # with — long tags collide with the neighbouring panel's axis label.
        others = [n.replace("log_", "") for n in clash if n != names[i]]
        k = 3
        while k < len(stem) and any(o[:k] == stem[:k] for o in others):
            k += 1
        out[i] = lab.rstrip("$") + rf"^{{\rm {stem[:k]}}}$"
    return out


def _polish_corner(fig, n, values, sigmas):
    """Resize and re-tick an upstream corner plot so N>3 stays readable.

    `corner_plot` hardcodes figsize=(10,8) and a '{x:.3f}' tick format. Neither
    survives seven parameters spanning values from 1.5e1 to -1.2e1 with sigmas
    from 3e-1 to 7e-4.
    """
    fig.set_size_inches(2.15 * n, 1.95 * n)
    axes = np.array(fig.axes)

    def fmt_for(sigma):
        dec = int(max(0, np.ceil(-np.log10(abs(sigma))) + 1)) if sigma > 0 else 3
        return "{x:." + str(min(dec, 6)) + "f}"

    for ax in axes:
        ax.tick_params(labelsize=8)
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_offset_text().set_visible(False)
    # bottom row -> x ticks per column; left column -> y ticks per row
    grid = {}
    for ax in axes:
        grid[(ax.get_subplotspec().rowspan.start,
              ax.get_subplotspec().colspan.start)] = ax
    for j in range(n):
        ax = grid.get((n - 1, j))
        if ax is not None:
            ax.xaxis.set_major_formatter(fmt_for(sigmas[j]))
            ax.set_xticks(values[j] + np.array([-2, 0, 2]) * sigmas[j])
            ax.tick_params(axis="x", rotation=45, labelsize=8)
    for i in range(1, n):
        ax = grid.get((i, 0))
        if ax is not None:
            ax.yaxis.set_major_formatter(fmt_for(sigmas[i]))
            ax.set_yticks(values[i] + np.array([-2, 0, 2]) * sigmas[i])
            ax.tick_params(axis="y", labelsize=8)
    fig.subplots_adjust(wspace=0.12, hspace=0.12,
                        left=0.11, bottom=0.10, right=0.98, top=0.98)


def plot_injection(fish, component, freq=None, snr=None, pls=None,
                   ax=None, title=None):
    """Injected signal vs the LISA PLS and the per-channel noise curves."""
    freq = fish.my_freq if freq is None else freq
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    signal = fish.signal_models[component].template(freq)
    ax.loglog(freq, signal, color="crimson", lw=2.2, zorder=5,
              label=fish.signal_models[component].model_label)

    for name, model in fish.signal_models.items():
        if name == component:
            continue
        ax.loglog(freq, model.template(freq), lw=1.2, ls="--", alpha=0.8,
                  label=model.model_label or name)

    if pls is None:
        pls = fish.compute_PLS()
    ax.loglog(freq, pls, color="k", ls=":", lw=1.8,
              label=r"LISA PLS (SNR $=10$)")

    ax.set_xlabel(r"$f\ [\mathrm{Hz}]$")
    ax.set_ylabel(r"$h^2\Omega_{\rm GW}$")
    ax.set_xlim(freq[0], freq[-1])
    pos = signal[signal > 0]
    ax.set_ylim(max(pos.max() * 1e-8, 1e-20), pos.max() * 3e2)
    if title is None and snr is not None:
        title = rf"Injection — SNR $= {snr:.0f}$"
    if title:
        ax.set_title(title)
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(alpha=0.25, which="both", lw=0.4)
    plt.tight_layout()
    return ax.figure, ax


def signal_derivatives(fish, component, freq):
    """dOmega/dtheta for the signal component, shape (n_params, n_freq)."""
    return np.asarray(fish.signal_models[component].dtemplate(freq))


def predictive_grid(template, theta, n=160, decades_below=2.0):
    """A frequency grid covering the signal band, for the predictive.

    The Fisher integral wants the full 1000-point LISA grid, but the predictive
    only needs the band where Omega_GW is appreciable — and every exact draw
    costs a C++ solve, so the grid is worth shrinking. Runs from `decades_below`
    the cutoff up to just past it.
    """
    f_cut = template.f_cut(theta[-1])
    return np.geomspace(f_cut * 10.0**-decades_below, f_cut * 1.02, int(n))


def posterior_predictive(fish, component, cov, freq=None, n_samples=2000,
                         seed=0, n_exact=0, mode="log"):
    """Posterior predictive on Omega_GW(f) by propagating the Fisher covariance.

    Parameters
    ----------
    mode : {'log', 'linear'}
        ``'log'`` (default) propagates ``d log Omega / d theta``, giving a
        log-normal predictive. ``'linear'`` propagates ``d Omega / d theta``.

        Prefer ``'log'``. Omega_GW is *exactly* bilinear in P_zeta, so
        ``d log Omega / d log_A_s = 2 ln 10`` is a constant and the amplitude
        direction is captured with no linearisation error at all — whereas the
        linear-in-Omega form truncates it, which matters here because
        sigma(log_A_s) ~ 0.16 already means a factor ~2 in Omega at 1 sigma.
        ``'log'`` also cannot produce a negative spectrum, so the bands do not
        spike where a linear band crosses zero.

    Returns a dict with the fiducial spectrum, the fractional 1-sigma spread,
    percentile bands from `n_samples` draws, and (if `n_exact` > 0) exact
    template re-evaluations on `n_exact` of those draws, for validation.
    """
    if mode not in ("log", "linear"):
        raise ValueError(f"mode must be 'log' or 'linear', got {mode!r}")

    freq = fish.my_freq if freq is None else freq
    model = fish.signal_models[component]
    names = model.parameter_names
    theta0 = np.asarray(model.parameter_vals, dtype=float)

    fid = model.template(freq)
    dfid = signal_derivatives(fish, component, freq)      # (n_par, n_freq)
    csig = fish.parameter_block(cov, names)               # marginalised

    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(theta0, csig, size=n_samples)
    support = fid > 0

    if mode == "log":
        # Only where the spectrum carries signal. At the cutoff Omega falls by
        # orders of magnitude between adjacent grid points, so d log Omega/d
        # theta diverges there and exp() of it produces meaningless spikes.
        support = support & (fid > fid.max() * 1e-6)
        dlog = np.zeros_like(dfid)
        dlog[:, support] = dfid[:, support] / fid[support]
        # sigma_lnOmega(f)^2 = d_i lnOmega C_ij d_j lnOmega
        sigma_ln = np.sqrt(np.einsum("if,ij,jf->f", dlog, csig, dlog))
        curves = fid[None, :] * np.exp((draws - theta0) @ dlog)
        sigma = fid * sigma_ln
    else:
        sigma_ln = None
        curves = fid[None, :] + (draws - theta0) @ dfid
        sigma = np.sqrt(np.einsum("if,ij,jf->f", dfid, csig, dfid))

    out = {
        "freq": freq, "fiducial": fid, "sigma": sigma, "sigma_ln": sigma_ln,
        "mode": mode, "support": support,
        "theta0": theta0, "names": list(names), "cov": csig,
        "draws": draws, "curves": curves,
        "q": {q: np.percentile(curves, q, axis=0)
              for q in (2.5, 16, 50, 84, 97.5)},
    }

    if n_exact > 0:
        idx = rng.choice(n_samples, size=min(n_exact, n_samples), replace=False)
        exact = np.array([
            model.template(freq, list(draws[i])) for i in idx
        ])
        out["exact"] = exact
        out["exact_theta"] = draws[idx]
        out["coverage"] = predictive_coverage(out)
    return out


def exact_predictive(fish, component, cov, template, theta, n_draws=120,
                     n_freq=160, seed=0, decades_below=2.0, progress=True):
    """Posterior predictive built by *re-evaluating the model* on draws.

    The propagated bands from `posterior_predictive` assume Omega_GW responds
    linearly to the parameters over a 1-sigma excursion. That assumption is weak
    here: sigma(log_beta) ~ 0.3 spans beta_tilde ~ 130-600, and over that range
    the spectrum changes shape, not just amplitude. This function makes no such
    assumption — it draws theta from the Gaussian parameter posterior and runs
    the full SIGWAY + SIGWKernels solve for each one.

    That costs one C++ solve per draw, hence the reduced frequency grid.

    Returns the grid, every drawn curve, and the pointwise percentile bands.
    """
    model = fish.signal_models[component]
    names = model.parameter_names
    theta0 = np.asarray(theta, dtype=float)
    csig = fish.parameter_block(cov, names)

    freq = predictive_grid(template, theta0, n=n_freq,
                           decades_below=decades_below)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(theta0, csig, size=n_draws)

    fid = model.template(freq, list(theta0))
    curves = np.empty((n_draws, len(freq)))
    t0 = time.time()
    for i, th in enumerate(draws):
        curves[i] = model.template(freq, list(th))
        if progress and (i + 1) % 20 == 0:
            el = time.time() - t0
            print(f"    exact draw {i + 1}/{n_draws}  "
                  f"({el:.0f} s elapsed, ~{el / (i + 1) * (n_draws - i - 1):.0f} s left)")

    q = {p: np.percentile(curves, p, axis=0) for p in (2.5, 16, 50, 84, 97.5)}
    return {
        "freq": freq, "fiducial": fid, "curves": curves, "draws": draws,
        "q": q, "names": list(names), "theta0": theta0, "cov": csig,
    }


def compare_predictives(pp, ep, floor=1e-3):
    """Fraction of *exact* draws falling inside the *propagated* bands.

    This is the honest test of the Fisher linearisation at the spectrum level.
    If the propagated bands were a good description these would come out near
    0.68 and 0.95; substantially lower means Omega_GW responds nonlinearly to
    the parameters over a 1-sigma excursion, and only the exact bands should be
    shown. Evaluated where the injection carries signal (Omega > floor * peak).
    """
    ef, ecurves, efid = ep["freq"], ep["curves"], ep["fiducial"]
    m = efid > efid.max() * floor
    lf, lfid = np.log(pp["freq"]), pp["fiducial"]
    ok = lfid > 0

    def onto(band):
        # interpolate the band in log-log onto the exact grid
        return np.exp(np.interp(np.log(ef[m]), lf[ok],
                                np.log(np.maximum(band[ok], 1e-300))))

    out = {}
    for lvl, (lo, hi) in ((68, (16, 84)), (95, (2.5, 97.5))):
        blo, bhi = onto(pp["q"][lo]), onto(pp["q"][hi])
        inside = (ecurves[:, m] >= blo) & (ecurves[:, m] <= bhi)
        out[lvl] = float(inside.mean())
    return out


def predictive_coverage(pp):
    """Fraction of exact draws inside the 68% / 95% predictive bands.

    An honest check on the linearisation: if the propagated bands are a good
    description of the true spectrum-level posterior, these should come out
    near 0.68 and 0.95. Evaluated only where the injected spectrum carries
    signal (Omega > 1e-3 * peak), since the far tail is irrelevant to the fit.
    """
    if "exact" not in pp:
        return None
    fid, q = pp["fiducial"], pp["q"]
    m = fid > fid.max() * 1e-3
    out = {}
    for lvl, (lo, hi) in ((68, (16, 84)), (95, (2.5, 97.5))):
        inside = ((pp["exact"][:, m] >= q[lo][m]) &
                  (pp["exact"][:, m] <= q[hi][m]))
        out[lvl] = float(inside.mean())
    return out


def plot_reconstruction(ep, pp=None, pls=None, ax=None, title=None,
                        show_draws=True, max_draws=60):
    """Injected spectrum with 68% / 95% posterior-predictive bands.

    `ep` is the *exact* predictive from `exact_predictive` — the bands come from
    re-solving the model on posterior draws, so they make no linearity
    assumption. If `pp` (the propagated predictive) is also given, its 68% band
    is overlaid as a dashed comparison, which is where the Fisher linearisation
    becomes visible.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 5.5))
    f, fid, q = ep["freq"], ep["fiducial"], ep["q"]
    peak = fid.max()
    floor = peak * 1e-6

    if show_draws:
        sel = ep["curves"][:max_draws]
        for j, curve in enumerate(sel):
            ax.loglog(f, np.clip(curve, floor * 1e-2, None), color="steelblue",
                      lw=0.5, alpha=0.30,
                      label="posterior draws (exact)" if j == 0 else None)

    ax.fill_between(f, np.clip(q[2.5], floor * 1e-2, None),
                    np.clip(q[97.5], floor * 1e-2, None),
                    color="crimson", alpha=0.20, lw=0, label=f"95{_pc()} predictive")
    ax.fill_between(f, np.clip(q[16], floor * 1e-2, None),
                    np.clip(q[84], floor * 1e-2, None),
                    color="crimson", alpha=0.38, lw=0, label=f"68{_pc()} predictive")

    if pp is not None:
        pf, pq, pfid = pp["freq"], pp["q"], pp["fiducial"]
        m = pfid > pfid.max() * 1e-6
        ax.loglog(pf[m], pq[16][m], color="darkgreen", ls="--", lw=1.2,
                  label=f"68{_pc()} propagated (Fisher-linear)")
        ax.loglog(pf[m], pq[84][m], color="darkgreen", ls="--", lw=1.2)

    # Mask any interior zero (a kernel failure, see
    # FiniteTransitionTemplate.interior_zeros) so it does not draw a fake cliff, and
    # mark it explicitly rather than hiding it.
    inner = np.zeros(len(fid), bool)
    inner[1:-1] = (fid[1:-1] <= 0) & (fid[:-2] > 0) & (fid[2:] > 0)
    fid_plot = np.where(inner, np.nan, fid)
    ax.loglog(f, fid_plot, color="k", lw=2.2, zorder=6, label="injected")
    if inner.any():
        ax.plot(f[inner], np.sqrt(fid[np.roll(inner, -1)] * fid[np.roll(inner, 1)]),
                "x", color="red", ms=9, mew=2, zorder=8,
                label="kernel returned 0 (flagged, not patched)")

    if pls is not None and "pls_freq" in ep:
        ax.loglog(ep["pls_freq"], pls, color="grey", ls=":", lw=1.6,
                  label=r"LISA PLS (SNR $=10$)")

    ax.set_xlabel(r"$f\ [\mathrm{Hz}]$")
    ax.set_ylabel(r"$h^2\Omega_{\rm GW}$")
    ax.set_xlim(f[0], f[-1])
    ax.set_ylim(floor, peak * 30)
    ax.set_title(title or "Reconstruction — posterior predictive")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(alpha=0.25, which="both", lw=0.4)
    plt.tight_layout()
    return ax.figure, ax


def plot_relative_reconstruction(ep, pp=None, ax=None, title=None):
    """The same bands as a ratio to the injection — where the model is pinned."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 4.5))
    f, fid, q = ep["freq"], ep["fiducial"], ep["q"]
    m = fid > fid.max() * 1e-6
    ax.fill_between(f[m], q[2.5][m] / fid[m], q[97.5][m] / fid[m],
                    color="crimson", alpha=0.20, lw=0, label=f"95{_pc()} (exact)")
    ax.fill_between(f[m], q[16][m] / fid[m], q[84][m] / fid[m],
                    color="crimson", alpha=0.38, lw=0, label=f"68{_pc()} (exact)")
    if pp is not None:
        pf, pq, pfid = pp["freq"], pp["q"], pp["fiducial"]
        mm = pfid > pfid.max() * 1e-6
        ax.plot(pf[mm], pq[16][mm] / pfid[mm], color="darkgreen", ls="--",
                lw=1.2, label=f"68{_pc()} propagated")
        ax.plot(pf[mm], pq[84][mm] / pfid[mm], color="darkgreen", ls="--",
                lw=1.2)
    ax.axhline(1.0, color="k", lw=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$f\ [\mathrm{Hz}]$")
    ax.set_ylabel(r"$\Omega_{\rm GW}/\Omega_{\rm GW}^{\rm inj}$")
    ax.set_xlim(f[m][0], f[m][-1])
    # Scale to the exact bands. The propagated band diverges at the cutoff
    # (that is the point of showing it), so letting it set the limits would
    # compress everything informative into a single line.
    lo = np.nanmin(q[2.5][m] / fid[m])
    hi = np.nanmax(q[97.5][m] / fid[m])
    ax.set_ylim(max(lo * 0.5, 1e-4), min(hi * 2.0, 1e3))
    ax.set_title(title or "Fractional reconstruction uncertainty")
    ax.legend(fontsize=10, ncol=2)
    ax.grid(alpha=0.25, which="both", lw=0.4)
    plt.tight_layout()
    return ax.figure, ax
