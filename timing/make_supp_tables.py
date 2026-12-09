"""Supplementary Tables 1-4 (analyses S1-S3, plan section 11.14) as markdown. Aggregate statistics only.

Reads semisynth/supp.csv (benchmark), evalbench_runs (stored benchmark truth), supp_real.csv and evalbench_real.csv
(MIMIC-IV) and writes 论文_可评估性/supplementary_tables.md.
"""
import os
import re
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

import run_supp as rs
from semisynth_timing import SIM
from labels import lab as plab                                  # readable policy names for the paper

HOME = SIM.parent
OUT = Path(os.environ.get("PAPER_DIR", Path(__file__).resolve().parents[2] / "论文_可评估性")) / "supplementary_tables.md"
KINDS = ("lin", "hgb", "deep")
KLAB = {"lin": "Linear", "hgb": "Gradient-boosted", "deep": "Recurrent (deep)"}
GLAB = {"replace": "Replace-the-clinician", "class": "Class-at-start", "deadline": "Deadline-6h",
        "forced": "Forced-start"}
WLAB = {"": "none", "_trunc": r"$\sqrt{m}$ × mean", "_cap100": "cap 100"}
BLOCKS = [("Original scenarios, n = 9,126 (40 replicates)", lambda x: (x.n == rs.NFULL) & x.scenario.isin(rs.ORIG)),
          ("Realistic-timing scenarios, n = 9,126 (20 replicates)", lambda x: (x.n == rs.NFULL) & x.scenario.isin(rs.LOW)),
          ("Original scenarios, n = 3,000 (40 replicates)", lambda x: (x.n == rs.NSMALL) & x.scenario.isin(rs.ORIG))]
S1_POL = [("bcq_0.1", "BCQ-style, threshold 0.1"), ("bcq_0.03", "BCQ-style, threshold 0.03"),
          ("bcq_0.01", "BCQ-style, threshold 0.01"), ("bcq_class", "BCQ-style, class only"),
          ("cql_0.1", r"CQL-style, $\alpha = 0.1$"), ("cql_0.02", r"CQL-style, $\alpha = 0.02$")]
POLS = ["t4_ice", "fqi_lin", "fqi_deep", "fqi_cql", "fqi_bcq", "natpol_q", "natpol_bcq", "best_single",
        "deadline_6h_A", "forced_s0_A"]


def pct(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.0f}"


def cfm(r):
    return f"{pct(r['cover'])} / {pct(r['false'])} / {pct(r['missed'])}"


def num(v, d=2):
    return f"{v:,.{d}f}" if abs(v) < 1e4 else f"{v:,.0f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def load_bench():
    df = pd.read_csv(SIM / "supp.csv")
    b, _ = rs.check(df)
    truth = b[b.estimator == "DR_lin"][["scenario", "draw", "n", "policy", "truth", "true_gain"]]
    std = df[df.family == "std"].drop(columns=["truth", "true_gain"]).merge(truth, on=["scenario", "draw", "n", "policy"])
    std["grp"] = std.policy.map(rs.GROUP)
    return df, b, std


def t1(df, b):
    L = ["## Supplementary Table 1 | Less conservative offline reinforcement learning (S1)", "",
         "Started ≤ 48 h: share of evaluation patients the policy starts within 48 h on their observed histories "
         "(mean across replicates; range). True gain: mean across replicates (range), pp. Interval metrics are "
         "coverage / false-benefit rate / missed-gain rate (%); – where no replicate had a true gain of that sign. "
         "Main-analysis policies are shown for reference.", ""]
    s1 = df[df.family == "s1"]
    for label, sel in BLOCKS[:2]:
        L += [f"**{label}**", ""]
        rows = []
        for p, lab in [("fqi_deep", plab("fqi_deep") + " (main, unconstrained)"),
                       ("fqi_cql", plab("fqi_cql") + r" (main, $\alpha = 0.5$)"),
                       ("fqi_bcq", plab("fqi_bcq") + " (main, threshold 0.3)")]:
            r = df[sel(df) & (df.family == "std") & (df.policy == p) & (df.estimator == "DR_lin")]
            tg = 100 * b[sel(b) & (b.policy == p) & (b.estimator == "DR_lin")].true_gain
            rows.append([lab, f"{r.start48.mean():.2f}", f"{tg.mean():+.1f} ({tg.min():+.1f} to {tg.max():+.1f})",
                         f"{100 * (tg > 0).mean():.0f}", "", "", "", "", ""])
        for p, lab in S1_POL:
            g = s1[sel(s1) & (s1.policy == p)]
            one = g[g.estimator == "DR_lin"]
            tg = 100 * one.true_gain
            cells = [cfm(rs.rates(g[g.estimator == e])) for e in ("CONC", "FQE_hgb", "DR_hgb", "DR_hgb_trunc")]
            rows.append([lab, f"{one.start48.mean():.2f} ({one.start48.min():.2f}–{one.start48.max():.2f})",
                         f"{tg.mean():+.1f} ({tg.min():+.1f} to {tg.max():+.1f})", f"{100 * (tg > 0).mean():.0f}",
                         f"{one.ess.median():.0f}"] + cells)
        L += table(["Policy", "Started ≤ 48 h", "True gain, pp", "Gain > 0, %", "Median ESS", "Concordance",
                    "FQE-hgb", "DR-hgb", "DR-hgb, truncated"], rows) + [""]
    return L


def t2(std):
    L = ["## Supplementary Table 2 | Doubly robust estimation with truncated weights (S2)", "",
         "Per-decision DR with cumulative weights untruncated, truncated at $\\sqrt{m}$ times their mean at each step "
         "($m$, evaluation patients) or capped at 100, by outcome model. Cells: coverage / false-benefit rate / "
         "missed-gain rate (%), then root-mean-squared error of the estimated gain (pp).", ""]
    for label, sel in BLOCKS:
        g = std[sel(std)]
        rows = []
        for grp in ("replace", "class", "deadline", "forced"):
            for suf in ("", "_trunc", "_cap100"):
                cells = []
                for kd in KINDS:
                    r = rs.rates(g[(g.grp == grp) & (g.estimator == f"DR_{kd}{suf}")])
                    cells += [cfm(r), num(r["rmse"])]
                rows.append([GLAB[grp] if suf == "" else "", WLAB[suf]] + cells)
        L += [f"**{label}**", ""]
        L += table(["Policy group", "Weights"] + sum([[f"{KLAB[k]}: cov / false / missed", "RMSE"] for k in KINDS], []),
                   rows) + [""]
    return L


def t4(std):
    L = ["## Supplementary Table 4 | Benchmark check of a gradient-boosted behaviour model (S3)", "",
         "The simulated clinicians follow a logistic two-part behaviour model, so the logistic model is correctly "
         "specified. Cells: coverage / false-benefit rate / missed-gain rate (%) and root-mean-squared error (pp) "
         "of DR with gradient-boosted outcome models; median ESS and median mean importance weight across "
         "evaluations.", ""]
    for label, sel in BLOCKS:
        g = std[sel(std)]
        rows = []
        for grp in ("replace", "class", "deadline", "forced"):
            h = g[(g.grp == grp) & (g.estimator == "DR_hgb")]
            h1 = g[(g.grp == grp) & (g.estimator == "DR_hgb_hgbbeh")].copy()
            r0, r1 = rs.rates(h), rs.rates(h1)
            rows.append([GLAB[grp], f"{cfm(r0)}; {num(r0['rmse'])}", f"{cfm(r1)}; {num(r1['rmse'])}",
                         f"{h.ess.median():.0f} → {h1.ess_hgbbeh.median():.0f}",
                         f"{h.wmean.median():.2f} → {h1.wmean_hgbbeh.median():.2f}"])
        L += [f"**{label}**", ""]
        L += table(["Policy group", "DR-hgb, logistic behaviour model", "DR-hgb, gradient-boosted behaviour model",
                    "Median ESS", "Median mean weight"], rows) + [""]
    return L


def claims(h):
    lo, hi = h.est_gain - 1.96 * h.se_gain, h.est_gain + 1.96 * h.se_gain
    return f"{100 * h.est_gain.median():+.1f} ({int((lo > 0).sum())}/{int((hi < 0).sum())})"


def t3():
    df, real = pd.read_csv(HOME / "supp_real.csv"), pd.read_csv(HOME / "evalbench_real.csv")
    allr = pd.concat([df, real[real.estimator.isin(["IS", "WIS"])]], ignore_index=True)
    L = ["## Supplementary Table 3 | MIMIC-IV: truncated weights (S2) and a gradient-boosted behaviour model (S3)",
         "", "Five random splits into learning and evaluation halves. Mean weight and ESS: median across splits "
         "(ESS range). Estimates: median gain over clinicians across splits, pp (number of splits with the 95% "
         "interval above / below zero). DR uses gradient-boosted outcome models; with linear and recurrent outcome "
         "models no policy had an interval above zero in more than one split under any variant.", ""]
    rows = []
    for p in POLS:
        a = real[(real.policy == p) & (real.estimator == "DR_hgb")]
        b = df[(df.policy == p) & (df.estimator == "DR_hgb_hgbbeh")]
        cell = lambda e: claims(allr[(allr.policy == p) & (allr.estimator == e)])        # noqa: E731
        rows.append([plab(p), f"{a.wmean.median():.2f} → {b.wmean.median():.2f}",
                     f"{a.ess.median():,.0f} ({a.ess.min():,.0f}–{a.ess.max():,.0f}) → "
                     f"{b.ess.median():,.0f} ({b.ess.min():,.0f}–{b.ess.max():,.0f})",
                     cell("DR_hgb"), cell("DR_hgb_trunc"), cell("DR_hgb_cap100"), cell("DR_hgb_hgbbeh"),
                     cell("DR_hgb_hgbbeh_trunc"), cell("IS"), cell("IS_hgbbeh")])
    L += table(["Policy", "Mean weight, logistic → HGB", "ESS, logistic → HGB", "DR", r"DR, $\sqrt{m}$ × mean", "DR, cap 100",
                "DR, HGB behaviour", r"DR, HGB behaviour, $\sqrt{m}$ × mean", "IS", "IS, HGB behaviour"], rows) + [""]
    return L


def main():
    df, b, std = load_bench()
    L = ["# Supplementary Tables 1–4", "",
         "Supplementary analyses S1–S3, specified after the main results and before any of their own results were "
         "examined (Methods). Generated by code/timing/make_supp_tables.py from aggregate outputs.", ""]
    L += t1(df, b) + t2(std) + t3() + t4(std)
    text = re.sub(r"(?<![A-Za-z_])-(?=\d)", "\u2212", "\n".join(L))       # typographic minus in numbers
    OUT.write_text(text, encoding="utf-8")
    print(f"   wrote {OUT.name}: {len(L)} lines")


if __name__ == "__main__":
    main()
