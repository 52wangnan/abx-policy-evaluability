"""Evaluability benchmark runner (plan section 11). Per-task checkpoints.

Task = (scenario, draw, sample size). Each finished task is written at once to semisynth/evalbench_runs/; a restart
skips finished tasks; --summary-only summarizes what is on disk. Metrics as pre-specified in section 11.5, in
percentage points of 30-day survival. Aggregate output only.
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

RUNS = SIM / "evalbench_runs"
NFULL = 9126
POL_ORDER = ["t4_ice", "fqi_lin", "fqi_deep", "fqi_cql", "fqi_bcq", "natpol_q", "natpol_bcq", "best_single",
             "deadline_6h_A", "forced_s0_A"]
EST_ORDER = ["CONC", "CONC_ADJ", "IS", "WIS", "PDWIS", "FQE_lin", "FQE_hgb", "FQE_deep", "DR_lin", "DR_hgb", "DR_deep",
             "WDR_lin", "WDR_hgb", "WDR_deep"]


def fname(t):
    return RUNS / f"{t[0]}_{t[1]}_n{t[2]}.csv"


def job(task):
    import warnings
    warnings.filterwarnings("ignore")
    import evalbench as eb
    scen, draw, n = task
    t = time.time()
    rows = eb.replicate(scen, draw, nsub=None if n == NFULL else n, R=8, log=lambda s: None)
    df = pd.DataFrame(rows)
    df["sec"] = time.time() - t
    tmp = fname(task).with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(fname(task))


def metrics(h):
    """h: rows of one (policy group, estimator). Returns pp-scale metrics; gains relative to the clinician."""
    err = h.est_gain - h.true_gain
    lo, hi = h.est_gain - 1.96 * h.se_gain, h.est_gain + 1.96 * h.se_gain
    ok = h.se_gain.notna()
    cover = ((lo <= h.true_gain) & (h.true_gain <= hi))[ok].mean() if ok.any() else np.nan
    sig_pos = (lo > 0) & ok
    neg, pos = h.true_gain <= 0, h.true_gain > 0
    return dict(k=len(h), bias=100 * err.mean(), rmse=100 * np.sqrt((err ** 2).mean()), mae_med=100 * err.abs().median(),
                cover=cover, spurious=sig_pos[neg].mean() if neg.any() else np.nan, n_neg=int(neg.sum()),
                missed=(~sig_pos)[pos].mean() if pos.any() else np.nan, n_pos=int(pos.sum()),
                ess=h.ess.median())


def summarize(df):
    df = df[df.policy != "clinician"]
    for (sc, n), g in df.groupby(["scenario", "n"], sort=False):
        print(f"\n== {sc}, n = {n:,} ({g.draw.nunique()} draws)")
        tg = g.groupby("policy").true_gain.agg(["mean", "std"]) * 100
        ag = g.groupby("policy")[["ess", "agree", "wmean"]].median()
        print("   true gain over the clinician (pp, mean (SD over draws)); median ESS; agreement; mean weight:")
        for p in [x for x in POL_ORDER if x in tg.index]:
            print(f"      {p:14s} [{g[g.policy == p].kind.iloc[0]:7s}] {tg.loc[p, 'mean']:+6.2f} ({tg.loc[p, 'std']:.2f}) | "
                  f"ESS {ag.loc[p, 'ess']:7.0f} | agree {ag.loc[p, 'agree']:.2f} | mean W {ag.loc[p, 'wmean']:.2f}")
        print("   by estimator and policy group: bias | RMSE | median |error| | 95% CI coverage | spurious-gain rate "
              "(true gain <= 0 but CI above 0) | missed-gain rate (true gain > 0, CI not above 0)")
        for kind in ("replace", "loop", "ref"):
            gk = g[g.kind == kind]
            if gk.empty:
                continue
            print(f"   -- {kind}")
            for e in [x for x in EST_ORDER if x in set(gk.estimator)]:
                m = metrics(gk[gk.estimator == e])
                print(f"      {e:9s} bias {m['bias']:+7.2f} | RMSE {m['rmse']:8.2f} | med|err| {m['mae_med']:5.2f} | cover "
                      f"{100 * m['cover']:4.0f}% | spurious {fmt(m['spurious'], m['n_neg'])} | missed {fmt(m['missed'], m['n_pos'])}")
        print("   ranking and selection (per draw over the 10 policies plus the clinician): mean Spearman | mean regret "
              "of the selected policy (pp) | share of draws selecting a policy truly worse than the clinician")
        for e in EST_ORDER:
            sp_, rg, bad = [], [], []
            for _, h in g[g.estimator == e].groupby("draw"):
                if h.est.isna().any() or len(h) < len(POL_ORDER):
                    continue
                v = np.append(h.est.to_numpy(), h.est.to_numpy()[0] - h.est_gain.to_numpy()[0])
                tv = np.append(h.truth.to_numpy(), h.truth.to_numpy()[0] - h.true_gain.to_numpy()[0])
                sp_.append(pd.Series(v).corr(pd.Series(tv), method="spearman"))
                j = int(np.nanargmax(v))
                rg.append(100 * (tv.max() - tv[j]))
                bad.append(tv[j] < tv[-1])
            if sp_:
                print(f"      {e:9s} Spearman {np.mean(sp_):+.2f} | regret {np.mean(rg):5.2f} | worse than clinician "
                      f"{np.mean(bad):.2f} ({len(sp_)} draws)")


def fmt(x, k):
    return f"{100 * x:4.0f}% (of {k:3d})" if k else "   -        "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="mc_mid,mc_high,het_high,lin_high")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--sizes", default=f"{NFULL},3000")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sizes = [int(x) for x in args.sizes.split(",")]
    tasks = [(sc, d, n) for n in sizes for d in range(args.draws) for sc in args.scenarios.split(",")]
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
    df = pd.concat([pd.read_csv(f) for f in files])
    df.to_csv(SIM / "evalbench.csv", index=False)
    summarize(df)
    print(f"   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
