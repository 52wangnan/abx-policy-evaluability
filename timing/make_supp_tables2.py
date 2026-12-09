"""Supplementary Tables 6-8: the aggregate benchmark and MIMIC-IV outputs behind Figs 2, 4 and 6, as markdown.
Aggregate statistics only.

Reads semisynth/evalbench_runs and semisynth/robust_fqe.csv (benchmark) and evalbench_real.csv and
robust_fqe_real.csv (MIMIC-IV), with the loaders and metric definitions of make_figures.py, and writes
论文_可评估性/supplementary_tables_bench.md.
"""
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

sys.argv = sys.argv[:1]
import make_figures as mf
from labels import lab

OUT = Path(os.environ.get("PAPER_DIR", Path(__file__).resolve().parents[2] / "论文_可评估性")) / "supplementary_tables_bench.md"
EST = ["CONC", "CONC_ADJ", "IS", "WIS", "PDWIS", "FQE_lin", "FQE_hgb", "FQE_deep", "DR_lin", "DR_hgb", "DR_deep",
       "WDR_lin", "WDR_hgb", "WDR_deep"]
LAB = {**mf.EST_LAB, "WDR_lin": "WDR-lin"}
LAB.update({e + "_refit": LAB[e] + ", refit" for e in mf.REFIT})
GLAB = {"replace": "Replace", "class": "Class", "deadline": "Deadline", "forced": "Forced"}
GRPS = list(GLAB)


def pct(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.0f}"


def cfm(r):
    return f"{pct(r['cover'])} / {pct(r['spurious'])} / {pct(r['missed'])}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def with_refit(b):
    rob = mf.refit_rows()
    r = rob[["scenario", "draw", "policy", "estimator", "se_gain_refit"]]
    f = b[(b.n == mf.NFULL) & b.estimator.isin(mf.REFIT)].merge(r, on=["scenario", "draw", "policy", "estimator"])
    f["se_gain"], f["estimator"] = 100 * f.se_gain_refit, f.estimator + "_refit"
    return pd.concat([b, f.drop(columns="se_gain_refit")], ignore_index=True)


BLOCKS = [("Original scenarios, n = 9,126 (40 replicates)", lambda x: (x.n == mf.NFULL) & ~x.lowtime),
          ("Original scenarios, n = 3,000 (40 replicates)", lambda x: (x.n == mf.NSMALL) & ~x.lowtime),
          ("Realistic-timing scenarios, n = 9,126 (20 replicates)", lambda x: (x.n == mf.NFULL) & x.lowtime)]


def t5(b):
    L = ["## Supplementary Table 6 | Learned policies: true gain, effective sample size and weights", "",
         "True gain over clinicians in 30-day survival, pp: mean across replicates (range). ESS, effective sample "
         "size of the cumulative importance weights in the evaluation half (for class-at-start policies, of the "
         "weights at the clinician's start step): median (interquartile range). Agreement: share of evaluation "
         "patients whose observed care agreed with the policy, %: median (interquartile range). Mean weight: mean "
         "cumulative importance weight under the logistic two-part behaviour model: median (range). Its expectation "
         "is 1 when the behaviour model is correct; medians below 1 for policies far from usual care arise because "
         "the expectation is carried by rare, very large weights.", ""]
    g0 = b[b.estimator == "WIS"]                                   # policy-level columns repeat across estimators
    for label, sel in BLOCKS:
        g = g0[sel(g0)]
        rows = []
        for p in mf.POL:
            h = g[g.policy == p]
            q = lambda c, f="{:,.0f}": (f"{f.format(h[c].median())} ({f.format(h[c].quantile(.25))}–"   # noqa: E731
                                        f"{f.format(h[c].quantile(.75))})")
            rows.append([lab(p), GLAB[mf.GRP[p]], f"{h.true_gain.mean():+.1f} ({h.true_gain.min():+.1f} to "
                         f"{h.true_gain.max():+.1f})", f"{100 * (h.true_gain > 0).mean():.0f}", q("ess"),
                         q("agree_pct", "{:.0f}"),
                         f"{h.wmean.median():.2f} ({h.wmean.min():.2f}–{h.wmean.max():.2f})"])
        L += [f"**{label}**", ""]
        L += table(["Policy", "Group", "True gain, pp", "Gain > 0, %", "ESS", "Agreement, %", "Mean weight"],
                   rows) + [""]
    return L


def t6(b):
    L = ["## Supplementary Table 7 | Performance of each evaluation method in each scenario", "",
         "Cells for each policy group: coverage of the 95% interval for the true gain / false benefit claims (true "
         "gain ≤ 0, interval above zero) / missed benefit (true gain > 0, interval not above zero), %; – where no "
         "evaluation had a true gain of that sign. Each scenario has ten replicates: 50 evaluations of "
         "replace-the-clinician policies, 30 of class-at-start policies and 10 each of the deadline and forced-start "
         "policies. RMSE: root-mean-squared error of the estimated gain over all ten policies, pp. Spearman: mean "
         "over replicates of the rank correlation between estimated and true values of the ten policies and the "
         "clinicians. Refit rows: FQE with nuisance models refitted in each bootstrap resample (n = 9,126 only); "
         "their point estimates, and hence RMSE and Spearman, equal those of the fixed-nuisance rows. For "
         "class-at-start policies, which have one weighted decision, PDWIS equals WIS and WDR equals DR.", ""]
    for n in (mf.NFULL, mf.NSMALL):
        for sc in mf.SCEN:
            g = b[(b.n == n) & (b.scenario == sc)]
            if g.empty:
                continue
            ests = (EST[:8] + [e + "_refit" for e in mf.REFIT] + EST[8:]) if n == mf.NFULL else EST
            rows = []
            for e in ests:
                h = g[g.estimator == e]
                cells = [cfm(mf.rates(h[h.grp == k])) for k in GRPS]
                if e.endswith("_refit"):
                    rmse, rho = "", ""
                else:
                    rmse = np.sqrt(((h.est_gain - h.true_gain) ** 2).mean())
                    rmse = f"{rmse:,.1f}" if rmse < 1e4 else f"{rmse:,.0f}"
                    rk = mf.ranking(h)
                    rho = f"{rk.spearman.mean():.2f}" if len(rk) else "–"
                rows.append([LAB[e]] + cells + [rmse, rho])
            L += [f"**{lab(sc)}, n = {n:,}**", ""]
            L += table(["Method"] + [f"{GLAB[k]}: cov / false / missed" for k in GRPS] + ["RMSE, pp", "Spearman"],
                       rows) + [""]
    return L


def t7():
    r = pd.read_csv(mf.HOME / "evalbench_real.csv")
    rb = pd.read_csv(mf.HOME / "robust_fqe_real.csv")[["seed", "policy", "estimator", "se_gain_refit"]]
    rr = r[r.estimator.isin(mf.REFIT)].merge(rb, on=["seed", "policy", "estimator"])
    rr["se_gain"], rr["estimator"] = rr.se_gain_refit, rr.estimator + "_refit"
    r = pd.concat([r, rr.drop(columns="se_gain_refit")], ignore_index=True)
    for c in ("est_gain", "se_gain"):
        r[c] = 100 * r[c]
    L = ["## Supplementary Table 8 | MIMIC-IV: estimated gain of every policy by every method", "",
         "Five random splits into learning and evaluation halves. Cells: median estimated gain in 30-day survival "
         "over clinicians across splits, pp (number of splits with the 95% interval above / below zero). Refit: FQE "
         "intervals with nuisance models refitted in each of 30 bootstrap resamples.", ""]
    ests = EST[:8] + [e + "_refit" for e in mf.REFIT] + EST[8:]
    for title, pols in (("Replace-the-clinician policies", mf.POL[:5]),
                        ("Class-at-start and early-start policies", mf.POL[5:])):
        rows = []
        for e in ests:
            row = [LAB[e]]
            for p in pols:
                h = r[(r.estimator == e) & (r.policy == p)]
                lo, hi = h.est_gain - 1.96 * h.se_gain, h.est_gain + 1.96 * h.se_gain
                v = h.est_gain.median()
                v = f"{v:+.1f}" if abs(v) < 100 else f"{v:+,.0f}"
                row.append(f"{v} ({int((lo > 0).sum())}/{int((hi < 0).sum())})")
            rows.append(row)
        L += [f"**{title}**", ""]
        L += table(["Method"] + [lab(p) for p in pols], rows) + [""]
    return L


def main():
    b = with_refit(mf.load_bench())
    b["agree_pct"] = 100 * b.agree if b.agree.max() <= 1.0 else b.agree
    L = ["# Supplementary Tables 6–8", "",
         "Aggregate benchmark and MIMIC-IV outputs behind Figs 2, 4 and 6. Generated by "
         "code/timing/make_supp_tables2.py.", ""]
    L += t5(b) + t6(b) + t7()
    text = re.sub(r"(?<![A-Za-z_])-(?=\d)", "−", "\n".join(L))       # typographic minus in numbers
    OUT.write_text(text, encoding="utf-8")
    print(f"   wrote {OUT.name}: {len(L)} lines")


if __name__ == "__main__":
    main()
