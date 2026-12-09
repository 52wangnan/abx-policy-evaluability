"""MIMIC-IV part of supplementary analyses S2 and S3 (plan section 11.14). Per-split checkpoints.

For each split seed (0-4, as in evalbench_real) the policies are re-learned exactly as in evalbench_real.run_seed.
S3: every OPE estimator is recomputed with a gradient-boosted behaviour model (suffix "_hgbbeh"); estimators that
do not use the behaviour model (FQE of every policy except the deadline) must reproduce evalbench_real.csv.
S2: per-decision DR with truncated weights under both behaviour models ("_trunc", "_cap100"); the untruncated DR
with the logistic model must reproduce evalbench_real.csv. Run with OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 8, the
setting of the stored real-data run (section 11.13). Aggregate output only.
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd

from semisynth_timing import SIM

HOME = SIM.parent
RUNS, REAL = HOME / "supp_real_runs", HOME / "evalbench_real.csv"
POLS = ["t4_ice", "fqi_lin", "fqi_deep", "fqi_cql", "fqi_bcq", "natpol_q", "natpol_bcq", "best_single",
        "deadline_6h_A", "forced_s0_A"]
KINDS = ("lin", "hgb", "deep")


def fname(seed):
    return RUNS / f"split{seed}.csv"


def job(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import evalbench as eb
    import evalbench_real as er
    import evalbench_robust_real as rr
    import evalbench_supp as es
    t = time.time()
    d = er.load()
    act, B, X, full, nat = rr.learn_real(d, seed)
    nu = eb.Nuisance(d, act, B, X, seed=seed)
    bp_h = es.bp_hgb_crossfit(d, act, nu)
    nu_h = copy.copy(nu)
    nu_h.bp = bp_h
    Xadj = np.concatenate([d.F[:, 0], d.pre[:, -1]], 1)
    rows = []

    def add(nm, res, diag):
        for est, v in res.items():
            if est.startswith("_"):
                continue
            suf = "_hgbbeh" if "_hgbbeh" in est else ""
            ess, wm = diag.get(suf, (np.nan, np.nan))
            rows.append(dict(seed=seed, policy=nm, estimator=est, est=v[0], se=v[1], est_gain=v[2], se_gain=v[3],
                             ess=ess, wmean=wm))

    pis = {nm: (eb.pi_onehot(pa), eb.pi_onehot(pa)) for nm, pa in full.items()}
    pis["deadline_6h_A"] = (eb.pi_deadline(nu.bp), eb.pi_deadline(bp_h))
    for nm, (pi_l, pi_h) in pis.items():
        res_h = eb.ope_full(d, act, B, pi_h, nu_h, Xadj)
        ext, diag = es.dr_full(d, act, B, {"": (pi_l, nu.bp), "_hgbbeh": (pi_h, bp_h)}, nu)
        add(nm, {f"{k}_hgbbeh": v for k, v in res_h.items() if not k.startswith("_")}, {"_hgbbeh": (res_h["_ess"],
                                                                                                    res_h["_wmean"])})
        add(nm, ext, diag)
    for nm, rec in nat.items():
        res_h = eb.ope_natclass(d, act, B, rec, nu_h, Xadj)
        ext, diag = es.dr_nat(d, act, B, rec, nu, {"": nu.bp, "_hgbbeh": bp_h})
        add(nm, {f"{k}_hgbbeh": v for k, v in res_h.items() if not k.startswith("_")}, {"_hgbbeh": (res_h["_ess"],
                                                                                                    res_h["_wmean"])})
        add(nm, ext, diag)
    df = pd.DataFrame(rows).drop_duplicates(["seed", "policy", "estimator"])
    df["sec"] = time.time() - t
    return df


def check(df):
    real = pd.read_csv(REAL)
    a = df[df.estimator.isin([f"DR_{k}" for k in KINDS])].merge(real, on=["seed", "policy", "estimator"],
                                                                 suffixes=("", "_r"))
    f = df[df.estimator.isin([f"FQE_{k}_hgbbeh" for k in KINDS]) & (df.policy != "deadline_6h_A")].copy()
    f["estimator"] = f.estimator.str.replace("_hgbbeh", "")
    f = f.merge(real, on=["seed", "policy", "estimator"], suffixes=("", "_r"))
    da, df_ = np.abs(a.est - a.est_r).max(), np.abs(f.est - f.est_r).max()
    a["d"] = np.abs(a.est - a.est_r)
    a["rel"], a["rse"] = a.d / np.abs(a.est_r).clip(1e-12), a.d / a.se_r.clip(1e-12)
    a["dw"] = np.abs(a.wmean - a.wmean_r) / np.abs(a.wmean_r).clip(1e-12)
    print(f"   check: DR (logistic) rows {len(a)}, max |diff| {da:.1e}, max |diff| / SE {a.rse.max():.1e}; "
          f"FQE (behaviour-free) rows {len(f)}, max |diff| {df_:.1e}")
    print("   DR (logistic) by policy: max |diff|, max relative diff, max |diff| / SE, relative diff of mean weight, "
          "stored mean weight")
    for p, g in a.groupby("policy"):
        print(f"      {p:14s} {g.d.max():.1e}  {g.rel.max():.1e}  {g.rse.max():.1e}  {g.dw.max():.1e}  "
              f"{g.wmean_r.iloc[0]:.3g}")
    return real, df_, a.rse.max()


def claims(h):
    lo, hi = h.est_gain - 1.96 * h.se_gain, h.est_gain + 1.96 * h.se_gain
    return int((lo > 0).sum()), int((hi < 0).sum())


def summarize(df):
    real, _, _ = check(df)
    ns = df.seed.nunique()
    r0 = real[real.estimator.isin(["IS", "WIS", "PDWIS", "WDR_lin", "WDR_hgb", "WDR_deep"])]
    allr = pd.concat([df, r0], ignore_index=True)
    print(f"\n== MIMIC-IV, {ns} splits: weight diagnostics, logistic -> gradient-boosted behaviour model "
          "(medians across splits)")
    for p in POLS:
        a = real[(real.policy == p) & (real.estimator == "DR_hgb")]
        b = df[(df.policy == p) & (df.estimator == "DR_hgb_hgbbeh")]
        print(f"   {p:14s} mean weight {a.wmean.median():6.2f} -> {b.wmean.median():6.2f} | ESS {a.ess.median():8.1f} -> "
              f"{b.ess.median():8.1f} | ESS range {a.ess.min():.0f}-{a.ess.max():.0f} -> {b.ess.min():.0f}-{b.ess.max():.0f}")
    print("\n   splits with interval above 0 / below 0 (median gain, pp)")
    groups = [("DR (logistic)", ""), ("DR trunc", "_trunc"), ("DR cap100", "_cap100"), ("DR HGB-beh", "_hgbbeh"),
              ("DR HGB-beh trunc", "_hgbbeh_trunc")]
    for kd in KINDS:
        print(f"   -- outcome model {kd}")
        for p in POLS:
            cells = []
            for lab, suf in groups:
                h = allr[(allr.policy == p) & (allr.estimator == f"DR_{kd}{suf}")]
                a, b = claims(h)
                cells.append(f"{lab} {100 * h.est_gain.median():+7.2f} {a}/{b}")
            print(f"      {p:14s} " + " | ".join(cells))
    print("\n   other estimators with the gradient-boosted behaviour model (logistic -> HGB): splits above / below 0")
    for e in ("IS", "WIS", "PDWIS", "WDR_hgb"):
        cells = []
        for p in POLS:
            a = claims(allr[(allr.policy == p) & (allr.estimator == e)])
            b = claims(allr[(allr.policy == p) & (allr.estimator == f"{e}_hgbbeh")])
            cells.append(f"{p} {a[0]}/{a[1]}->{b[0]}/{b[1]}")
        print(f"   {e:8s} " + "; ".join(cells))
    print("\n   withholding policies, per split: DR-hgb gain (pp) untruncated | trunc | cap100 | HGB-beh | HGB-beh trunc")
    for p in ("fqi_cql", "fqi_bcq"):
        for s in sorted(df.seed.unique()):
            v = [allr[(allr.policy == p) & (allr.seed == s) & (allr.estimator == f"DR_hgb{suf}")].est_gain.iloc[0]
                 for _, suf in groups]
            print(f"      {p} split {s}: " + " | ".join(f"{100 * x:+10.2f}" for x in v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.smoke:
        df = job(0)
        _, dfqe, dr_se = check(df)
        ok = dfqe <= 1e-6 and dr_se <= 0.01
        print(f"   smoke test {'passed' if ok else 'FAILED'} (FQE <= 1e-6; DR within 1% of its SE) "
              f"({time.time() - t0:.0f}s)")
        if ok:                                       # identical to job(0): keep it as the split-0 checkpoint
            RUNS.mkdir(parents=True, exist_ok=True)
            df.to_csv(fname(0), index=False)
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    for s in range(args.seeds):
        if args.summary_only or fname(s).exists():
            continue
        try:
            df = job(s)
            tmp = fname(s).with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(fname(s))
            print(f"   done split {s} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as err:                                      # noqa: BLE001
            print(f"   split {s} failed: {type(err).__name__}: {str(err)[:200]}", flush=True)
    files = [fname(s) for s in range(args.seeds) if fname(s).exists()]
    if not files:
        print("   no finished splits")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(HOME / "supp_real.csv", index=False)
    summarize(df)
    print(f"   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
