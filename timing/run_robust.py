"""Runner for robustness analysis 2 (plan section 11.10): refit-bootstrap FQE / DM intervals. Per-task checkpoints.

Task = (scenario, draw) at n = 9,126. Each finished task goes to semisynth/robust_runs/; a restart skips finished
tasks. The summary merges the stored benchmark rows (truth, point estimates, fixed-nuisance SEs) with the refit
SEs and compares coverage, spurious-gain and missed-gain rates. Aggregate output only.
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

RUNS, BENCH = SIM / "robust_runs", SIM / "evalbench_runs"
NB, NFULL = 30, 9126
GROUP = {"t4_ice": "replace", "fqi_lin": "replace", "fqi_deep": "replace", "fqi_cql": "replace", "fqi_bcq": "replace",
         "natpol_q": "loop_class", "natpol_bcq": "loop_class", "best_single": "loop_class",
         "deadline_6h_A": "deadline", "forced_s0_A": "forced"}


def fname(t):
    return RUNS / f"{t[0]}_{t[1]}_n{NFULL}.csv"


def job(task):
    import warnings
    warnings.filterwarnings("ignore")
    import evalbench_robust as er
    scen, draw = task
    t = time.time()
    df = pd.DataFrame(er.refit_bootstrap(scen, draw, None, NB=NB, log=lambda s: None))
    df["sec"] = time.time() - t
    tmp = fname(task).with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(fname(task))


def rates(h, se_col, lo=None, hi=None):
    lo = h.est_gain - 1.96 * h[se_col] if lo is None else lo
    hi = h.est_gain + 1.96 * h[se_col] if hi is None else hi
    cover = ((lo <= h.true_gain) & (h.true_gain <= hi)).mean()
    sig = lo > 0
    neg, pos = h.true_gain <= 0, h.true_gain > 0
    return (100 * cover, 100 * sig[neg].mean() if neg.any() else np.nan, int(neg.sum()),
            100 * (~sig)[pos].mean() if pos.any() else np.nan, int(pos.sum()))


def summarize(rob):
    bench = pd.concat([pd.read_csv(BENCH / f"{s}_{d}_n{NFULL}.csv") for s, d in rob[["scenario", "draw"]].drop_duplicates()
                       .itertuples(index=False)])
    m = bench.merge(rob, on=["scenario", "draw", "policy", "estimator"], how="inner", suffixes=("", "_r"))
    m = m[m.policy != "clinician"]
    m["grp"] = m.policy.map(GROUP)
    print(f"   merged rows {len(m)}; max |point estimate - recomputed| {np.abs(m.est - m.est_check).max():.1e}")
    blocks = [("original 4 scenarios", m[~m.scenario.str.contains("lowtime")]),
              ("realistic-timing scenarios", m[m.scenario.str.contains("lowtime")])]
    for label, g in blocks:
        if g.empty:
            continue
        print(f"\n== {label}: {g[['scenario', 'draw']].drop_duplicates().shape[0]} replicates, n = {NFULL:,}")
        print("   coverage | spurious-gain rate (of true gain <= 0) | missed-gain rate (of true gain > 0): fixed-nuisance "
              "SE (main analysis) -> refit bootstrap (Wald) -> refit bootstrap (percentile)")
        for grp in ("replace", "loop_class", "deadline", "forced"):
            gg = g[g.grp == grp]
            print(f"   -- {grp}")
            for e in ("FQE_lin", "FQE_hgb", "FQE_deep"):
                h = gg[gg.estimator == e]
                a = rates(h, "se_gain")
                b = rates(h, "se_gain_refit")
                c = rates(h, None, lo=h.gain_q025, hi=h.gain_q975)
                ratio = (h.se_gain_refit / h.se_gain).median()
                print(f"      {e:9s} cover {a[0]:3.0f}% -> {b[0]:3.0f}% -> {c[0]:3.0f}% | spurious {fmt(a[1], a[2])} -> "
                      f"{fmt(b[1], b[2])} -> {fmt(c[1], c[2])} | missed {fmt(a[3], a[4])} -> {fmt(b[3], b[4])} -> "
                      f"{fmt(c[3], c[4])} | SE ratio refit/fixed {ratio:.1f}")


def fmt(x, k):
    return f"{x:3.0f}% (of {k:3d})" if k else "   -        "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="mc_mid,mc_high,het_high,lin_high,mc_lowtime,het_lowtime")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(sc, d) for d in range(args.draws) for sc in args.scenarios.split(",")]
    missing = [t for t in tasks if not fname(t).exists()]
    todo = [] if args.summary_only else missing
    print(f"   {len(tasks) - len(missing)} of {len(tasks)} tasks on disk; running {len(todo)}", flush=True)
    if todo:
        with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as ex:
            futs = {ex.submit(job, t): t for t in todo}
            for fu in as_completed(futs):
                try:
                    fu.result()
                    print(f"   done {futs[fu]} ({time.time() - t0:.0f}s)", flush=True)
                except Exception as err:                              # noqa: BLE001
                    print(f"   task {futs[fu]} failed: {type(err).__name__}: {str(err)[:300]}", flush=True)
    files = [fname(t) for t in tasks if fname(t).exists()]
    if not files:
        print("   no finished tasks")
        return
    rob = pd.concat([pd.read_csv(f) for f in files])
    rob.to_csv(SIM / "robust_fqe.csv", index=False)
    summarize(rob)
    print(f"   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
