"""Runner for supplementary analyses S1-S3 on the benchmark (plan section 11.14). Per-task checkpoints.

Task = (scenario, draw, n): the 6 scenarios at n = 9,126 (60 replicates) and the 4 original scenarios at n = 3,000
(40 replicates). Each finished task goes to semisynth/supp_runs/; a restart skips finished tasks. --smoke runs one
task and checks it against the stored benchmark rows. Aggregate output only.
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

RUNS, BENCH = SIM / "supp_runs", SIM / "evalbench_runs"
NFULL, NSMALL = 9126, 3000
ORIG, LOW = ["mc_mid", "mc_high", "het_high", "lin_high"], ["mc_lowtime", "het_lowtime"]
GROUP = {"t4_ice": "replace", "fqi_lin": "replace", "fqi_deep": "replace", "fqi_cql": "replace", "fqi_bcq": "replace",
         "natpol_q": "class", "natpol_bcq": "class", "best_single": "class", "deadline_6h_A": "deadline",
         "forced_s0_A": "forced"}
S1 = ["bcq_0.1", "bcq_0.03", "bcq_0.01", "bcq_class", "cql_0.1", "cql_0.02"]
KINDS = ("lin", "hgb", "deep")


def fname(t):
    return RUNS / f"{t[0]}_{t[1]}_n{t[2]}.csv"


def job(task, out=True):
    import warnings
    warnings.filterwarnings("ignore")
    import evalbench_supp as es
    scen, draw, n = task
    t = time.time()
    df = pd.DataFrame(es.replicate_supp(scen, draw, nsub=None if n == NFULL else n))
    df["sec"] = time.time() - t
    if out:
        tmp = fname(task).with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(fname(task))
    return df


def load_bench(tasks):
    b = pd.concat([pd.read_csv(BENCH / f"{s}_{d}_n{n}.csv") for s, d, n in tasks])
    return b


def check(df):
    tasks = df[["scenario", "draw", "n"]].drop_duplicates().itertuples(index=False)
    b = load_bench(list(tasks))
    std = df[(df.family == "std") & df.estimator.isin([f"DR_{k}" for k in KINDS])]
    m = std.merge(b, on=["scenario", "draw", "n", "policy", "estimator"], suffixes=("", "_b"))
    clin = df[df.family == "check"].merge(b[(b.policy == "clinician")].drop_duplicates(["scenario", "draw", "n"]),
                                          on=["scenario", "draw", "n"], suffixes=("", "_b"))
    dv, dt = np.abs(m.est - m.est_b).max(), np.abs(clin.est - clin.truth_b).max()
    print(f"   check: DR rows matched {len(m)} of {len(std)}; max |DR - stored| {dv:.1e}; "
          f"max |clinician truth - stored| {dt:.1e}")
    return b, max(dv, dt)


def rates(h, lo=None):
    """pp metrics; gains relative to the clinician (est_gain, se_gain, true_gain in proportions)."""
    lo = h.est_gain - 1.96 * h.se_gain
    hi = h.est_gain + 1.96 * h.se_gain
    neg, pos = h.true_gain <= 0, h.true_gain > 0
    err = 100 * (h.est_gain - h.true_gain)
    return dict(k=len(h), cover=100 * ((lo <= h.true_gain) & (h.true_gain <= hi)).mean(),
                false=100 * (lo > 0)[neg].mean() if neg.any() else np.nan, n_neg=int(neg.sum()),
                missed=100 * (~(lo > 0))[pos].mean() if pos.any() else np.nan, n_pos=int(pos.sum()),
                rmse=float(np.sqrt((err ** 2).mean())), bias=float(err.mean()))


def fmt(r):
    f = f"{r['false']:3.0f}%" if r["n_neg"] else "  - "
    mi = f"{r['missed']:3.0f}%" if r["n_pos"] else "  - "
    return f"cover {r['cover']:3.0f}% | false {f} | missed {mi} | RMSE {r['rmse']:8.2f} | bias {r['bias']:+8.2f}"


def summarize(df):
    b, _ = check(df)
    truth = b[b.estimator == "DR_lin"][["scenario", "draw", "n", "policy", "truth", "true_gain"]]
    std = df[df.family == "std"].drop(columns=["truth", "true_gain"]).merge(truth, on=["scenario", "draw", "n", "policy"])
    std["grp"] = std.policy.map(GROUP)
    s1 = df[df.family == "s1"]
    ref = std[std.policy.isin(["fqi_deep", "fqi_cql", "fqi_bcq"])]
    blocks = [("original scenarios, n = 9,126", lambda x: (x.n == NFULL) & x.scenario.isin(ORIG)),
              ("realistic-timing scenarios, n = 9,126", lambda x: (x.n == NFULL) & x.scenario.isin(LOW)),
              ("original scenarios, n = 3,000", lambda x: (x.n == NSMALL) & x.scenario.isin(ORIG))]

    print("\n== S1: less conservative offline RL (true gain from the simulator; start48 = share of evaluation "
          "patients the policy starts within 48 h on their observed histories)")
    for label, sel in blocks:
        g, r = s1[sel(s1)], ref[sel(ref)]
        if g.empty:
            continue
        print(f"   -- {label}: {g[['scenario', 'draw']].drop_duplicates().shape[0]} replicates")
        bt = b[(b.estimator == "DR_lin") & b.policy.isin(["fqi_deep", "fqi_cql", "fqi_bcq"])]
        bt = bt[sel(bt)]
        for p in ["fqi_deep", "fqi_cql", "fqi_bcq"]:
            tg, st = 100 * bt[bt.policy == p].true_gain, r[(r.policy == p) & (r.estimator == "DR_lin")].start48
            print(f"      {p:10s} (main) start48 {st.mean():.2f} | true gain {tg.mean():+6.2f} [{tg.min():+6.2f}, "
                  f"{tg.max():+6.2f}], > 0 in {100 * (tg > 0).mean():3.0f}%")
        for p in S1:
            h = g[g.policy == p]
            one = h[h.estimator == "DR_hgb"]
            tg = 100 * one.true_gain
            print(f"      {p:10s}        start48 {one.start48.mean():.2f} [{one.start48.min():.2f}, {one.start48.max():.2f}] "
                  f"| true gain {tg.mean():+6.2f} [{tg.min():+6.2f}, {tg.max():+6.2f}], > 0 in {100 * (tg > 0).mean():3.0f}% "
                  f"| ESS median {one.ess.median():7.1f}")
            for e in ("CONC", "WIS", "FQE_hgb", "DR_hgb", "DR_hgb_trunc"):
                he = h[h.estimator == e]
                if len(he):
                    print(f"         {e:13s} {fmt(rates(he))}")

    print("\n== S2: DR with truncated weights (untruncated -> Ionides sqrt(m) x mean -> cap 100), by policy group")
    for label, sel in blocks:
        g = std[sel(std)]
        if g.empty:
            continue
        print(f"   -- {label}")
        for grp in ("replace", "class", "deadline", "forced"):
            print(f"      {grp}")
            for kd in KINDS:
                for suf in ("", "_trunc", "_cap100"):
                    h = g[(g.grp == grp) & (g.estimator == f"DR_{kd}{suf}")]
                    print(f"         DR_{kd + suf:12s} {fmt(rates(h))}")

    print("\n== S3 check: DR with a gradient-boosted behaviour model (benchmark truth is logistic)")
    for label, sel in blocks:
        g = std[sel(std)]
        if g.empty:
            continue
        print(f"   -- {label}")
        for grp in ("replace", "class", "deadline", "forced"):
            for kd in KINDS:
                h0 = g[(g.grp == grp) & (g.estimator == f"DR_{kd}")]
                h1 = g[(g.grp == grp) & (g.estimator == f"DR_{kd}_hgbbeh")]
                print(f"      {grp:8s} DR_{kd:4s} logistic {fmt(rates(h0))}")
                print(f"      {'':8s} DR_{kd:4s} HGB      {fmt(rates(h1))} | median ESS {h0.ess.median():7.1f} -> "
                      f"{h1.ess_hgbbeh.median():7.1f}; median mean weight {h0.wmean.median():.2f} -> "
                      f"{h1.wmean_hgbbeh.median():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.smoke:
        df = job(("mc_high", 0, NSMALL), out=False)
        _, dmax = check(df)
        print(f"   S1 true gains (pp): " + ", ".join(
            f"{p} {100 * df[(df.policy == p) & (df.estimator == 'DR_hgb')].true_gain.iloc[0]:+.2f}" for p in S1))
        print(f"   smoke test {'passed' if dmax <= 1e-6 else 'FAILED'} ({time.time() - t0:.0f}s)")
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    tasks = [(s, d, NFULL) for d in range(args.draws) for s in ORIG + LOW] + \
            [(s, d, NSMALL) for d in range(args.draws) for s in ORIG]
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
                    print(f"   task {futs[fu]} failed: {type(err).__name__}: {str(err)[:200]}", flush=True)
    files = [fname(t) for t in tasks if fname(t).exists()]
    if not files:
        print("   no finished tasks")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(SIM / "supp.csv", index=False)
    summarize(df)
    print(f"   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
