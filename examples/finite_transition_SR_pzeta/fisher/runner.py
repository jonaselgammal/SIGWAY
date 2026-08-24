#!/usr/bin/env python
"""Drive the gradual eMD->RD Fisher forecast end to end.

    python runner.py                     # full run: Fisher + all three plots
    python runner.py --validate          # derivative self-tests only, no plots
    python runner.py --no-exact          # skip exact posterior draws (faster)
    python runner.py -c other.yaml       # a different config

Outputs (under `output.plot_dir` / `output.data_dir` from the YAML):

    plots/injection.pdf        injected spectrum vs LISA PLS and noise
    plots/corner.pdf           Fisher ellipses for the signal parameters
    plots/reconstruction.pdf   posterior-predictive bands on Omega_GW(f)
    plots/reconstruction_relative.pdf
    fisher_results.npz         Fisher matrix, covariance, spectra, draws
    fisher_summary.txt         human-readable table

The heavy cost is the C++ kernel: one solve per (parameter vector) is ~10 s for
the in-band points, and the Fisher needs 1 + 2*n_signal_params of them.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ---------------------------------------------------------------------- #
#  Config
# ---------------------------------------------------------------------- #

def load_config(path):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    prior_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                              "priors.yaml")
    cfg["_priors"] = {}
    if os.path.isfile(prior_path):
        with open(prior_path) as fh:
            cfg["_priors"] = yaml.safe_load(fh) or {}
    return cfg


def build_signal_dict(cfg):
    """Resolve `signal_model.template` to a Template_Omega_gw instance."""
    from finite_transition_template import FiniteTransitionTemplate

    sm = dict(cfg["signal_model"])
    name = sm.get("template", "finite_transition")
    if name != "finite_transition":
        raise ValueError(
            f"unknown signal template {name!r}; this run only defines "
            "'finite_transition'. Any other name would be looked up in the SGWBinner "
            "template bank instead — add it explicitly if that is what you want."
        )
    template = FiniteTransitionTemplate(**(sm.get("kwargs") or {}))
    return {"sigw": {"template": template, "parameters": sm["parameters"]}}, template


def apply_priors(models, cfg):
    """Write 1-sigma prior widths into the per-model `normal_prior_scale`."""
    pcfg = cfg.get("_priors", {})
    if not pcfg.get("enabled", False):
        return {}
    priors = pcfg.get("priors", {}) or {}
    for mdict in models.values():
        scale = dict(mdict.get("normal_prior_scale", {}))
        for pname in (mdict.get("parameters") or {}):
            if pname in priors:
                scale[pname] = float(priors[pname])
        if scale:
            mdict["normal_prior_scale"] = scale
    return priors


# ---------------------------------------------------------------------- #
#  Validation
# ---------------------------------------------------------------------- #

def validate(template, cfg, freq):
    """Independent checks on the template before it is trusted.

    1. Omega_GW is bilinear in P_zeta -> d ln Omega / d log_A_s = 2 exactly.
    2. Omega_GW vanishes identically above f = 2*k_max (compact P_zeta support).
    3. The finite-difference step is in the second-order-convergent regime.
    """
    theta = [cfg["signal_model"]["parameters"][n]
             for n in template.parameterNames]
    print("\n" + "=" * 72)
    print("VALIDATION")
    print("=" * 72)

    ok = True

    val = template.check_amplitude_derivative(freq, theta)
    err = abs(val - 2.0) / 2.0
    status = "PASS" if err < 1e-2 else "FAIL"
    ok &= err < 1e-2
    print(f"[{status}] d ln Omega / d log_A_s = {val:.6f}  (exact 2.0, "
          f"rel. err {err:.2e})")

    f_cut = template.f_cut(theta[2])
    above = template.template(np.array([f_cut * 1.001, f_cut * 2, 1e-2]), *theta)
    status = "PASS" if np.all(above == 0.0) else "FAIL"
    ok &= bool(np.all(above == 0.0))
    print(f"[{status}] Omega == 0 above f_cut = {f_cut:.4e} Hz "
          f"(max {above.max():.3e})")

    saved = template.dstep
    errs = []
    for step in (0.02, 0.01):
        template.dstep = step
        errs.append(abs(template.check_amplitude_derivative(freq, theta) - 2.0))
    template.dstep = saved
    ratio = errs[0] / errs[1] if errs[1] > 0 else np.inf
    status = "PASS" if 2.5 < ratio < 6.0 else "WARN"
    ok &= 2.5 < ratio < 6.0
    print(f"[{status}] step halving reduces FD error by {ratio:.2f}x "
          f"(2nd order -> 4x)")

    bad = template.interior_zeros(freq, theta)
    if len(bad) == 0:
        print(f"[PASS] no interior zeros on the {int((freq < f_cut).sum())} "
              f"in-band grid points")
    else:
        print(f"[WARN] kernel returned exactly 0 at {len(bad)} interior "
              f"frequencies (solver failure, not physics):")
        for i in bad[:5]:
            print(f"         f = {freq[i]:.5e} Hz")
        print("       Not patched. See FiniteTransitionTemplate.interior_zeros.")

    print(f"\nC++ solves so far: {template.n_solves}")
    return ok


# ---------------------------------------------------------------------- #
#  Main
# ---------------------------------------------------------------------- #

_COVERAGE_MARK = "Posterior-predictive coverage"


def _append_coverage(path, cvg, n_draws):
    """Record the coverage check in the summary file (idempotent)."""
    if not os.path.isfile(path):
        return
    with open(path) as fh:
        text = fh.read()
    text = text.split(_COVERAGE_MARK)[0].rstrip("\n")
    block = (
        f"\n\n{_COVERAGE_MARK} ({n_draws} exact draws re-solved from the\n"
        f"Gaussian parameter posterior, checked against the linearly\n"
        f"propagated bands):\n"
        f"  68% band contains {cvg[68]:.1%} of exact draws  (target 68%)\n"
        f"  95% band contains {cvg[95]:.1%} of exact draws  (target 95%)\n"
    )
    if abs(cvg[95] - 0.95) > 0.15:
        block += (
            "  -> the Fisher linearisation does NOT describe the\n"
            "     spectrum-level posterior; the reconstruction plot uses the\n"
            "     exact bands. Parameter errors are still the standard Fisher\n"
            "     result, but are a lower bound on the true posterior width.\n"
        )
    with open(path, "w") as fh:
        fh.write(text + block)


def replot(config_path):
    """Rebuild the reconstruction plots from saved results — no C++ solves.

    The injection and corner plots need a live Fisher object, so those are left
    alone; this covers the two expensive-to-regenerate reconstruction figures.
    """
    cfg = load_config(config_path)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["text.usetex"] = bool(
        cfg.get("output", {}).get("use_tex", True))
    import fisher as fsh

    ocfg = cfg.get("output", {})
    data_dir = os.path.join(HERE, ocfg.get("data_dir", "."))
    plot_dir = os.path.join(HERE, ocfg.get("plot_dir", "plots"))
    npz = os.path.join(data_dir, "fisher_results.npz")
    if not os.path.isfile(npz):
        print(f"{npz} not found — run `python runner.py` first.")
        return 1
    d = np.load(npz, allow_pickle=True)
    if "exact_freq" not in d:
        print("saved results contain no exact predictive; rerun without "
              "--no-exact.")
        return 1

    ep = {"freq": d["exact_freq"], "fiducial": d["exact_fiducial"],
          "curves": d["exact_curves"], "draws": d["exact_theta"],
          "q": {2.5: d["exact_band_2p5"], 16: d["exact_band_16"],
                50: np.median(d["exact_curves"], axis=0),
                84: d["exact_band_84"], 97.5: d["exact_band_97p5"]}}
    pp = {"freq": d["freq"], "fiducial": d["omega_injected"],
          "q": {2.5: d["prop_band_2p5"], 16: d["prop_band_16"],
                84: d["prop_band_84"], 97.5: d["prop_band_97p5"]}}
    theta = [cfg["signal_model"]["parameters"][k]
             for k in ("log_A_s", "log_beta", "log_T_R")]
    snr = float(d["snr"])
    title = (rf"Reconstruction — SNR $={snr:.1f}$, "
             rf"$\tilde\beta = {10**theta[1]:.0f}$")

    cvg = fsh.compare_predictives(pp, ep)
    print(f"  coverage of exact draws by the propagated bands: "
          f"68% -> {cvg[68]:.1%}, 95% -> {cvg[95]:.1%}")
    _append_coverage(os.path.join(data_dir, "fisher_summary.txt"), cvg,
                     ep["curves"].shape[0])

    # Corner plots from the saved Fisher. Building the Fisher object costs
    # nothing (no C++ solves); only compute_fisher would.
    signal_models, template = build_signal_dict(cfg)
    signal_models.update(cfg.get("foreground_models", {}) or {})
    apply_priors(signal_models, cfg)
    SIGWFisher = fsh.make_fisher_class(cfg.get("fisher_code_path"))
    fish = SIGWFisher(lisa_parameters=cfg["lisa_parameters"],
                      signal_models=signal_models,
                      noise_model=cfg["noise_model"])
    F = d["fisher"]
    for params, name in ((None, "corner"),
                         (cfg.get("fisher", {}).get("corner_parameters"),
                          "corner_signal")):
        if name == "corner_signal" and not params:
            continue
        fig = fsh.plot_corner(fish, F, parameters=params, marginal=True)
        for ext in ocfg.get("formats", ["pdf"]):
            path = os.path.join(plot_dir, f"{name}.{ext}")
            fig.savefig(path, dpi=200 if ext == "png" else None,
                        bbox_inches="tight")
            print(f"  wrote {os.path.relpath(path, HERE)}")
        plt.close(fig)

    for fig, name in (
        (fsh.plot_reconstruction(ep, pp=pp, title=title)[0], "reconstruction"),
        (fsh.plot_relative_reconstruction(ep, pp=pp)[0],
         "reconstruction_relative"),
    ):
        for ext in ocfg.get("formats", ["pdf"]):
            path = os.path.join(plot_dir, f"{name}.{ext}")
            fig.savefig(path, dpi=200 if ext == "png" else None,
                        bbox_inches="tight")
            print(f"  wrote {os.path.relpath(path, HERE)}")
        plt.close(fig)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", default=os.path.join(HERE, "inputs_fisher.yaml"))
    ap.add_argument("--validate", action="store_true",
                    help="run the self-tests and exit")
    ap.add_argument("--no-exact", action="store_true",
                    help="skip exact posterior-draw re-evaluations")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--replot", action="store_true",
                    help="rebuild the plots from fisher_results.npz without "
                         "recomputing anything (no C++ solves)")
    args = ap.parse_args(argv)

    if args.replot:
        return replot(args.config)

    cfg = load_config(args.config)

    import matplotlib
    if args.no_plots:
        matplotlib.use("Agg")
    use_tex = cfg.get("output", {}).get("use_tex", True)
    import matplotlib.pyplot as plt
    matplotlib.rcParams["text.usetex"] = bool(use_tex)

    import fisher as fsh

    t_start = time.time()
    signal_models, template = build_signal_dict(cfg)
    signal_models.update(cfg.get("foreground_models", {}) or {})
    priors_used = apply_priors(signal_models, cfg)

    SIGWFisher = fsh.make_fisher_class(cfg.get("fisher_code_path"))
    SIGWFisher.fix_prior = cfg.get("_priors", {}).get("fix_prior", True)

    fish = SIGWFisher(
        lisa_parameters=cfg["lisa_parameters"],
        signal_models=signal_models,
        noise_model=cfg["noise_model"],
        verbose=False,
    )
    freq = fish.my_freq

    if args.validate:
        ok = validate(template, cfg, freq)
        return 0 if ok else 1

    print("=" * 72)
    print("GRADUAL eMD -> RD SIGW — LISA FISHER FORECAST")
    print("=" * 72)
    print(f"config      : {args.config}")
    print(f"channels    : {fish.noise_model.ch}")
    print(f"T_obs       : {fish.LISA_T_obs:.4e} s "
          f"({fish.LISA_T_obs / fsh.YEAR_S:.2f} yr)")
    print(f"band        : {freq[0]:.2e} - {freq[-1]:.2e} Hz "
          f"({len(freq)} points)")
    print(f"parameters  : {fish._get_all_names()}")
    print(f"priors      : {priors_used or 'none'}"
          f"   (fix_prior={SIGWFisher.fix_prior})")
    theta = [cfg["signal_model"]["parameters"][n]
             for n in template.parameterNames]
    print(f"injection   : log_A_s={theta[0]:.4f}  log_beta={theta[1]:.4f} "
          f"(beta={10**theta[1]:.0f})  log_T_R={theta[2]:.4f} "
          f"(T_R={10**theta[2]:.0f} GeV)")
    print(f"f_cut       : {template.f_cut(theta[2]):.4e} Hz")

    ok = validate(template, cfg, freq)
    if not ok:
        print("\n!! validation did not pass — results below are NOT trustworthy")

    # ---------------- SNR, PLS, Fisher ---------------- #
    print("\n" + "=" * 72)
    print("FISHER")
    print("=" * 72)
    t0 = time.time()
    snr = fish.compute_snr(component="sigw")
    print(f"SNR = {snr:.2f}   ({time.time() - t0:.1f} s)")

    pcfg = cfg.get("power_law_sensitivity", {})
    t0 = time.time()
    pls = fish.compute_PLS(
        snr_threshold=pcfg.get("snr_threshold", 10.0),
        alpha_range=tuple(pcfg.get("alpha_range", (-10, 10))),
        n_alpha=int(pcfg.get("n_alpha", 400)),
        f_ref=float(pcfg.get("f_ref", 1e-3)),
    )
    print(f"PLS computed ({time.time() - t0:.1f} s)")

    t0 = time.time()
    F = fish.compute_fisher(warn=cfg.get("fisher", {}).get("warn", True))
    cov = fish.covariance(F)
    print(f"Fisher + covariance ({time.time() - t0:.1f} s); "
          f"cond = {np.linalg.cond(F):.3e}")

    rows = fish.summary(F, cov)
    lines = []
    lines.append(f"{'parameter':<22}{'fiducial':>16}{'sigma':>14}{'rel.':>12}")
    lines.append("-" * 64)
    for r in rows:
        lines.append(f"{r['name']:<22}{r['value']:>16.6g}"
                     f"{r['sigma']:>14.4g}{r['relative']:>12.2%}")
    table = "\n".join(lines)
    print("\n" + table)

    sig = {r["name"]: r["sigma"] for r in rows}
    print(f"\nbeta_tilde measured to a factor "
          f"{10**sig['log_beta']:.2f} at 1 sigma "
          f"(log_beta = {theta[1]:.3f} +/- {sig['log_beta']:.3f})")
    print(f"T_R measured to {100 * (10**sig['log_T_R'] - 1):.1f}%")

    # ---------------- posterior predictive ---------------- #
    ppcfg = cfg.get("posterior_predictive", {})
    seed = int(ppcfg.get("seed", 0))
    print("\n" + "=" * 72)
    print("POSTERIOR PREDICTIVE")
    print("=" * 72)

    # (a) propagated bands: free, but assume Omega responds linearly to theta.
    t0 = time.time()
    pp = fsh.posterior_predictive(
        fish, "sigw", cov, freq=freq,
        n_samples=int(ppcfg.get("n_samples", 4000)),
        seed=seed, mode=ppcfg.get("mode", "log"),
    )
    print(f"propagated ({pp['mode']}-space, "
          f"{ppcfg.get('n_samples', 4000)} draws): {time.time() - t0:.1f} s")

    # (b) exact bands: one C++ solve per draw, no linearity assumption.
    ep = None
    n_exact = 0 if args.no_exact else int(ppcfg.get("n_exact", 0))
    if n_exact > 0:
        n_freq = int(ppcfg.get("exact_n_freq", 160))
        print(f"exact: {n_exact} draws x {n_freq} frequencies "
              f"(one C++ solve per draw)")
        t0 = time.time()
        ep = fsh.exact_predictive(
            fish, "sigw", cov, template, theta,
            n_draws=n_exact, n_freq=n_freq, seed=seed,
            decades_below=float(ppcfg.get("exact_decades_below", 2.0)),
        )
        print(f"  ({time.time() - t0:.1f} s)")

        cvg = fsh.compare_predictives(pp, ep)
        print(f"  coverage of exact draws by the propagated bands: "
              f"68% -> {cvg[68]:.1%} (target 68%), "
              f"95% -> {cvg[95]:.1%} (target 95%)")
        if abs(cvg[95] - 0.95) > 0.15:
            print("  !! the Fisher linearisation does NOT describe the "
                  "spectrum-level posterior here.")
            print("     The reconstruction plot uses the exact bands; the "
                  "propagated ones are shown dashed for comparison.")
    else:
        print("exact predictive skipped (--no-exact); reconstruction plot "
              "will use the propagated bands only")

    # ---------------- outputs ---------------- #
    ocfg = cfg.get("output", {})
    plot_dir = os.path.join(HERE, ocfg.get("plot_dir", "plots"))
    data_dir = os.path.join(HERE, ocfg.get("data_dir", "."))
    os.makedirs(plot_dir, exist_ok=True)
    formats = ocfg.get("formats", ["pdf"])

    def save(fig, name):
        for ext in formats:
            path = os.path.join(plot_dir, f"{name}.{ext}")
            fig.savefig(path, dpi=200 if ext == "png" else None,
                        bbox_inches="tight")
            print(f"  wrote {os.path.relpath(path, HERE)}")

    if not args.no_plots:
        print("\nplots:")
        fig, _ = fsh.plot_injection(fish, "sigw", freq=freq, snr=snr, pls=pls)
        save(fig, "injection")
        plt.close(fig)

        # Full corner: every parameter the Fisher varied. Marginalised, so the
        # contours match the sigmas in the table above.
        fig = fsh.plot_corner(fish, F, parameters=None, marginal=True)
        save(fig, "corner")
        plt.close(fig)

        corner_params = cfg.get("fisher", {}).get("corner_parameters")
        if corner_params:
            fig = fsh.plot_corner(fish, F, parameters=corner_params,
                                  marginal=True)
            save(fig, "corner_signal")
            plt.close(fig)

        title = (rf"Reconstruction — SNR $={snr:.1f}$, "
                 rf"$\tilde\beta = {10**theta[1]:.0f}$")
        if ep is not None:
            fig, _ = fsh.plot_reconstruction(ep, pp=pp, title=title)
            save(fig, "reconstruction")
            plt.close(fig)
            fig, _ = fsh.plot_relative_reconstruction(ep, pp=pp)
            save(fig, "reconstruction_relative")
            plt.close(fig)
        else:
            # No exact draws: fall back to the propagated bands, relabelled so
            # the plot cannot be mistaken for the exact result.
            fake = {"freq": pp["freq"], "fiducial": pp["fiducial"],
                    "q": pp["q"], "curves": np.empty((0, len(pp["freq"])))}
            fig, _ = fsh.plot_reconstruction(
                fake, title=title + " (propagated bands only)",
                show_draws=False)
            save(fig, "reconstruction")
            plt.close(fig)
            fig, _ = fsh.plot_relative_reconstruction(
                fake, title="Fractional uncertainty (propagated bands only)")
            save(fig, "reconstruction_relative")
            plt.close(fig)

    npz = os.path.join(data_dir, "fisher_results.npz")
    np.savez(
        npz,
        fisher=F, covariance=cov, freq=freq,
        omega_injected=pp["fiducial"], omega_sigma=pp["sigma"],
        pls=pls, snr=snr,
        parameter_names=np.array(fish._get_all_names()),
        parameter_values=np.array(fish._get_all_vals(), dtype=float),
        parameter_sigmas=np.array([r["sigma"] for r in rows]),
        signal_parameter_names=np.array(pp["names"]),
        signal_covariance=pp["cov"], draws=pp["draws"],
        prop_band_16=pp["q"][16], prop_band_84=pp["q"][84],
        prop_band_2p5=pp["q"][2.5], prop_band_97p5=pp["q"][97.5],
        **({"exact_freq": ep["freq"], "exact_curves": ep["curves"],
            "exact_theta": ep["draws"], "exact_fiducial": ep["fiducial"],
            "exact_band_16": ep["q"][16], "exact_band_84": ep["q"][84],
            "exact_band_2p5": ep["q"][2.5],
            "exact_band_97p5": ep["q"][97.5]} if ep is not None else {}),
    )
    print(f"\n  wrote {os.path.relpath(npz, HERE)}")

    summary_path = os.path.join(data_dir, "fisher_summary.txt")
    with open(summary_path, "w") as fh:
        fh.write("Gradual eMD -> RD SIGW — LISA Fisher forecast\n")
        fh.write(f"config: {args.config}\n")
        fh.write(f"T_obs: {fish.LISA_T_obs:.6e} s   channels: "
                 f"{fish.noise_model.ch}\n")
        fh.write(f"injection: " + json.dumps(cfg["signal_model"]["parameters"])
                 + "\n")
        fh.write(f"priors: {priors_used or 'none'}\n")
        fh.write(f"SNR: {snr:.4f}\n")
        fh.write(f"Fisher condition number: {np.linalg.cond(F):.6e}\n")
        fh.write(f"C++ kernel solves: {template.n_solves}\n\n")
        fh.write(table + "\n")
    if ep is not None:
        _append_coverage(summary_path, fsh.compare_predictives(pp, ep),
                         ep["curves"].shape[0])
    print(f"  wrote {os.path.relpath(summary_path, HERE)}")

    print(f"\ntotal C++ solves: {template.n_solves}")
    print(f"total wall clock: {time.time() - t_start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
