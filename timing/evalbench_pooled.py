"""Pooled summary of the evaluability benchmark over the four scenarios (section 11.5), per sample size.
Groups: pre-specified (replace / loop) and descriptive split of loop into class-at-start policies and the deadline.
Aggregate output only."""
import numpy as np
import pandas as pd

from run_evalbench import EST_ORDER, metrics
from semisynth_timing import SIM

df = pd.read_csv(SIM / "evalbench.csv")
df = df[df.policy != "clinician"]
grp = {"t4_ice": "replace", "fqi_lin": "replace", "fqi_deep": "replace", "fqi_cql": "replace", "fqi_bcq": "replace",
       "natpol_q": "loop_class", "natpol_bcq": "loop_class", "best_single": "loop_class", "deadline_6h_A": "deadline",
       "forced_s0_A": "forced"}
df["grp"] = df.policy.map(grp)
EST = ["CONC", "CONC_ADJ", "IS", "WIS", "PDWIS", "FQE_lin", "FQE_hgb", "FQE_deep", "DR_lin", "DR_hgb", "DR_deep", "WDR_hgb",
       "WDR_deep"]
for n, g in df.groupby("n", sort=False):
    print(f"\n==== n = {n:,}: pooled over 4 scenarios x 10 draws")
    print("   policy (true gain pp, median ESS):  " + "; ".join(
        f"{p} {100 * h.true_gain.mean():+.1f}/{h.ess.median():.0f}" for p, h in g[g.estimator == "DR_hgb"].groupby("policy")))
    for label, col, groups in (("pre-specified groups", "kind", ("replace", "loop")),
                               ("descriptive split", "grp", ("replace", "loop_class", "deadline", "forced"))):
        print(f"   [{label}] estimator: bias | RMSE | med|err| | cover | spurious | missed")
        for gr in groups:
            gk = g[g[col] == gr]
            print(f"   -- {gr} ({gk.policy.nunique()} policies)")
            for e in EST:
                m = metrics(gk[gk.estimator == e])
                sp = f"{100 * m['spurious']:3.0f}% of {m['n_neg']:3d}" if m['n_neg'] else "    -     "
                ms = f"{100 * m['missed']:3.0f}% of {m['n_pos']:3d}" if m['n_pos'] else "    -     "
                print(f"      {e:9s} {m['bias']:+8.2f} | {m['rmse']:8.2f} | {m['mae_med']:5.2f} | {100 * m['cover']:3.0f}% | {sp} | {ms}")
    print("   ranking over 10 policies + clinician (per draw): Spearman | regret pp | selected policy truly worse than clinician")
    for e in EST:
        sp_, rg, bad = [], [], []
        for _, h in g[g.estimator == e].groupby(["scenario", "draw"]):
            if h.est.isna().any() or len(h) < 10:
                continue
            v = np.append(h.est.to_numpy(), h.est.iloc[0] - h.est_gain.iloc[0])
            tv = np.append(h.truth.to_numpy(), h.truth.iloc[0] - h.true_gain.iloc[0])
            sp_.append(pd.Series(v).corr(pd.Series(tv), method="spearman"))
            j = int(np.nanargmax(v))
            rg.append(100 * (tv.max() - tv[j]))
            bad.append(tv[j] < tv[-1])
        print(f"      {e:9s} {np.mean(sp_):+.2f} | {np.mean(rg):5.2f} | {np.mean(bad):.2f} ({len(sp_)} draws)")
