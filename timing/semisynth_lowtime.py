"""Realistic-timing scenarios for the evaluability benchmark (plan section 11.10, robustness analysis 1).

In mc_* and het_* every patient gains 5-12 pp in 30-day survival when started at t0 with class A instead of the
clinician's timing, probably more than in reality. Here the pathogen growth rate (grow, grow_ne) is multiplied by a
factor m chosen by bisection so that this gain (forced start at t0 with A vs the clinician, true expected 30-day
survival) equals TARGET_GAIN; everything else is recalibrated to the same marginal targets as before (treated
within 48 h, death within 48 h, 30-day death, class shares). Confounding as in the *_high scenarios.
  mc_lowtime:  WorldMC base (little class heterogeneity)
  het_lowtime: WorldHet base (nonlinear class heterogeneity)
Writes {scen}.npz (factual draws in the layout of sim_policy.Data) and meta_lowtime.json (m and the calibrated
parameters). Aggregate output only; arrays stay in ~/mimic.
"""
import argparse
import json
import time

import numpy as np

from semisynth_het import HET, P_HET, PM_HET, WorldHet
from semisynth_multiclass import PM, WorldMC, calibrate
from semisynth_timing import SIM, K, P, load_real

LOWTIME = {"mc_lowtime": ("mc", (0.7, 1.0)), "het_lowtime": ("het", (0.7, 1.0))}
TARGET_GAIN, DRAWS, R_GAIN = 0.02, 10, 8
META = SIM / "meta_lowtime.json"


def build(scen, m, coh=None, X=None):
    if coh is None:
        coh, X, _, _ = load_real()
    base, (g, gc) = LOWTIME[scen]
    if base == "mc":
        p = dict(P)
        p["grow"], p["grow_ne"] = m * p["grow"], m * p["grow_ne"]
        w = WorldMC(coh, X, p, PM)
    else:
        p = dict(P_HET)
        p["grow"], p["grow_ne"] = m * p["grow"], m * p["grow_ne"]
        w = WorldHet(coh, X, p, PM_HET, HET, form="het")
    calibrate(w, g, gc)
    return w, g, gc


def gains(w, g, gc, R=R_GAIN, seed=21):
    nz = w.run(np.random.default_rng(seed), start=K, rep=R)[1]
    nat = w.run(nz, gamma=g, gamma_c=gc)[0]["p30"].mean()
    f0 = w.run(nz, start=0, cls=0)[0]["p30"].mean()
    never = w.run(nz, start=K)[0]["p30"].mean()
    return f0 - nat, nat - never


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=",".join(LOWTIME))
    ap.add_argument("--probe", default="", help="comma-separated multipliers to probe instead of building")
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    coh, X, _, _ = load_real()
    meta = json.loads(META.read_text()) if META.exists() else {}
    for scen in args.scenarios.split(","):
        if args.probe:
            for m in [float(x) for x in args.probe.split(",")]:
                w, g, gc = build(scen, m, coh, X)
                gt, ga = gains(w, g, gc)
                print(f"   {scen} m={m:.3f}: gain of t0 with A over the clinician {100 * gt:+.2f} pp; clinician over never "
                      f"{100 * ga:+.2f} pp ({time.time() - t0:.0f}s)", flush=True)
            continue
        lo, hi = 0.0, 1.0
        for _ in range(args.iters):
            m = (lo + hi) / 2
            w, g, gc = build(scen, m, coh, X)
            gt, _ = gains(w, g, gc)
            print(f"   {scen} bisect m={m:.4f}: gain {100 * gt:+.2f} pp ({time.time() - t0:.0f}s)", flush=True)
            lo, hi = (m, hi) if gt < TARGET_GAIN else (lo, m)
        m = (lo + hi) / 2
        w, g, gc = build(scen, m, coh, X)
        gt, ga = gains(w, g, gc, R=16, seed=99)
        draws = {k: [] for k in ("start", "cls", "death", "surv30", "Y", "meas", "G", "O")}
        for d in range(DRAWS):
            r, _ = w.run(np.random.default_rng(1000 + d), gamma=g, gamma_c=gc)
            for k in draws:
                draws[k].append(r[k][0])
        draws = {k: np.stack(v) for k, v in draws.items()}
        np.savez_compressed(SIM / f"{scen}.npz", **draws, gamma=g)
        meta[scen] = dict(m=m, gain_t0A=gt, gain_clin_vs_never=ga,
                          params={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in {**w.p, **w.pm}.items()})
        META.write_text(json.dumps(meta, indent=1))
        st = draws["start"][0]
        print(f"== {scen}: m = {m:.4f}; gain of t0 with A over the clinician {100 * gt:+.2f} pp (fresh noise, R = 16); "
              f"clinician over never {100 * ga:+.2f} pp; treated48 {(st < K).mean():.2f}; death48 "
              f"{(draws['death'][0] <= K - 1).mean():.3f}; death30 {1 - draws['surv30'][0].mean():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
