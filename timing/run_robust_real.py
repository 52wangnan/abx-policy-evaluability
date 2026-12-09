"""Runner for the MIMIC-IV refit-bootstrap FQE analysis (plan section 11.13). Per-split checkpoints.

Task = split seed (0-4, as in evalbench_real). Each finished split goes to robust_real_runs/; a restart skips
finished splits. --smoke runs split 0 with one bootstrap replicate and only checks the recomputed point estimates
against evalbench_real.csv. The summary compares, per policy x FQE kind, how many of the five splits give an interval
above / below zero with the fixed-nuisance SE (main analysis), the refit bootstrap (Wald) and the refit bootstrap
(percentile). Aggregate output only.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_THREADS", "2")
import argparse                                                   # noqa: E402
import time                                                       # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402

from semisynth_timing import SIM                                  # noqa: E402

HOME = SIM.parent
RUNS, REAL = HOME / "robust_real_runs", HOME / "evalbench_real.csv"
POLS = ["t4_ice", "fqi_lin", "fqi_deep", "fqi_cql", "fqi_bcq", "natpol_q", "natpol_bcq", "best_single",
        "deadline_6h_A", "forced_s0_A"]
EST = ["FQE_lin", "FQE_hgb", "FQE_deep"]


def fname(seed):
    return RUNS / f"split{seed}.csv"


def job(seed, nb):
    import warnings
    warnings.filterwarnings("ignore")
    import evalbench_real as er
    import evalbench_robust_real as rr
    t = time.time()
    d = er.load()
    df = pd.DataFrame(rr.refit_bootstrap_real(d, seed, NB=nb, log=lambda s: None))
    df["sec"] = time.time() - t
    return df


def check(df):
    real = pd.read_csv(REAL)
    m = real.merge(df, on=["seed", "policy", "estimator"], how="inner")
    dv, dg = np.abs(m.est - m.est_check).max(), np.abs(m.est_gain - m.gain_check).max()
    print(f"   matched rows {len(m)} of {len(df)}; max |value - stored| {dv:.1e}; max |gain - stored| {dg:.1e}")
    print("   max |gain - stored| by FQE kind: " + ", ".join(
        f"{e} {np.abs(h.est_gain - h.gain_check).max():.1e}" for e, h in m.groupby("estimator")))
    return m, max(dv, dg)


def summarize(rob):
    m, dmax = check(rob)
    nseed = m.seed.nunique()
    print(f"\n== MIMIC-IV, {nseed} splits (evaluation half 4,563 patients); refit bootstrap with {int(m.nb.min())} "
          "resamples")
    print("   per policy x FQE kind: median gain (pp) | splits with interval above 0 / below 0: fixed-nuisance SE (main "
          "analysis) -> refit bootstrap (Wald) -> refit bootstrap (percentile) | median SE ratio refit/fixed")
    for e in EST:
        print(f"   -- {e}")
        for p in POLS:
            h = m[(m.estimator == e) & (m.policy == p)]
            if h.empty:
                continue
            g, se, sr = h.est_gain, h.se_gain, h.se_gain_refit
            fx = ((g - 1.96 * se) > 0).sum(), ((g + 1.96 * se) < 0).sum()
            wd = ((g - 1.96 * sr) > 0).sum(), ((g + 1.96 * sr) < 0).sum()
            pc = (h.gain_q025 > 0).sum(), (h.gain_q975 < 0).sum()
            print(f"      {p:14s} {100 * g.median():+6.2f} | {fx[0]}/{fx[1]} -> {wd[0]}/{wd[1]} -> {pc[0]}/{pc[1]} | "
                  f"{(sr / se).median():.1f}")
    return dmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--nb", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.smoke:
        df = job(0, 1)
        _, dmax = check(df)
        print(f"   smoke test {'passed' if dmax <= 1e-6 else 'FAILED'} ({time.time() - t0:.0f}s)")
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    todo = [] if args.summary_only else [s for s in range(args.seeds) if not fname(s).exists()]
    print(f"   {args.seeds - len([s for s in range(args.seeds) if not fname(s).exists()])} of {args.seeds} splits on "
          f"disk; running {len(todo)}", flush=True)
    if todo:
        with ProcessPoolExecutor(min(args.workers, len(todo)), max_tasks_per_child=1) as ex:
            futs = {ex.submit(job, s, args.nb): s for s in todo}
            for fu in as_completed(futs):
                s = futs[fu]
                try:
                    df = fu.result()
                    tmp = fname(s).with_suffix(".tmp")
                    df.to_csv(tmp, index=False)
                    tmp.replace(fname(s))
                    print(f"   done split {s} ({time.time() - t0:.0f}s)", flush=True)
                except Exception as err:                              # noqa: BLE001
                    print(f"   split {s} failed: {type(err).__name__}: {str(err)[:200]}", flush=True)
    files = [fname(s) for s in range(args.seeds) if fname(s).exists()]
    if not files:
        print("   no finished splits")
        return
    rob = pd.concat([pd.read_csv(f) for f in files])
    rob.to_csv(HOME / "robust_fqe_real.csv", index=False)
    summarize(rob)
    print(f"   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
