"""Figures 2-6 of the evaluability manuscript (npj Digital Medicine layout) from aggregate results only.

Inputs (local, aggregate; no patient-level data are read):
  semisynth/evalbench_runs/*.csv  benchmark, one row per replicate x policy x estimator
  evalbench_real.csv              MIMIC-IV application, one row per split x policy x estimator
  semisynth/robust_fqe.csv        refit-bootstrap FQE intervals (optional; added to Fig. 4 when all tasks are done)
Output: 论文_可评估性/figures/fig{2..6}.{pdf,png} plus fig{2..6}_data.csv, the plotted summaries (table view and
source data of each figure).

Colour (dataviz reference palette, validated with validate_palette.js --pairs all, light mode):
  policy family = categorical slots 1-3 (blue, orange, aqua) + marker shape as the secondary channel;
  signed gains = diverging blue (benefit) <-> red (harm), grey midpoint, red arm matched to the blue steps in OKLab L;
  rates = sequential blue ramp.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402
import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D                             # noqa: E402
from matplotlib.patches import Rectangle                        # noqa: E402
from labels import POL_LABEL, SCEN_LABEL, lab                  # noqa: E402  readable names for the paper

HOME = Path(os.environ.get("MIMIC_WORK_DIR", Path.home() / "mimic")) / "derived" / "timing"
SIM = HOME / "semisynth"
OUT = Path(os.environ.get("PAPER_DIR", Path(__file__).resolve().parents[2] / "论文_可评估性")) / "figures"
NFULL, NSMALL = 9126, 3000

# ---- ink and colour ---------------------------------------------------------------------------------------------
TXT1, TXT2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
POL = ["t4_ice", "fqi_lin", "fqi_deep", "fqi_cql", "fqi_bcq", "natpol_q", "natpol_bcq", "best_single",
       "deadline_6h_A", "forced_s0_A"]
FAM = {**{p: "replace" for p in POL[:5]}, **{p: "class" for p in POL[5:8]}, "deadline_6h_A": "early",
       "forced_s0_A": "early"}
FAM_COL = {"replace": "#257de0", "class": "#f47230", "early": "#00b894"}
FAM_MK = {"replace": "o", "class": "s", "early": "D"}
FAM_LAB = {"replace": "Replace the clinician", "class": "Class at the clinician's start", "early": "Early-start rules"}
YPOL = np.array([0, 1, 2, 3, 4, 5.4, 6.4, 7.4, 8.8, 9.8])         # row positions, gaps between families
SCEN = ["mc_mid", "mc_high", "het_high", "lin_high", "mc_lowtime", "het_lowtime"]
EST = ["CONC", "CONC_ADJ", "IS", "WIS", "PDWIS", "FQE_lin", "FQE_hgb", "FQE_deep", "DR_lin", "DR_hgb", "DR_deep",
       "WDR_hgb", "WDR_deep"]
EST_LAB = {"CONC": "Concordance", "CONC_ADJ": "Concordance, adjusted", "IS": "IS", "WIS": "WIS", "PDWIS": "PDWIS",
           "FQE_lin": "FQE-lin", "FQE_hgb": "FQE-hgb", "FQE_deep": "FQE-deep", "DR_lin": "DR-lin", "DR_hgb": "DR-hgb",
           "DR_deep": "DR-deep", "WDR_hgb": "WDR-hgb", "WDR_deep": "WDR-deep"}
YEST = np.array([0, 1, 2.4, 3.4, 4.4, 5.8, 6.8, 7.8, 9.2, 10.2, 11.2, 12.2, 13.2])
REFIT = ["FQE_lin", "FQE_hgb", "FQE_deep"]                       # Fig. 4 rows with refit-bootstrap intervals
EST_R = EST[:8] + [e + "_refit" for e in REFIT] + EST[8:]
EST_LAB.update({e + "_refit": EST_LAB[e] + ", refit" for e in REFIT})
YEST_R = np.array([0, 1, 2.4, 3.4, 4.4, 5.8, 6.8, 7.8, 9.0, 10.0, 11.0, 12.4, 13.4, 14.4, 15.4, 16.4])
GROUPS = [("replace", "Replace"), ("class", "Class"), ("deadline", "Deadline"), ("forced", "Forced")]
GRP = {**{p: "replace" for p in POL[:5]}, **{p: "class" for p in POL[5:8]}, "deadline_6h_A": "deadline",
       "forced_s0_A": "forced"}
GRP_FAM = {"replace": "replace", "class": "class", "deadline": "early", "forced": "early"}

DIV = LinearSegmentedColormap.from_list("div", ["#75181a", "#a02629", "#d34544", "#ec857e", "#f8c3bd", "#efefef",
                                                "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
                                                "#0e3d7e"])

MM = 1 / 25.4
W2 = 180 * MM                                                     # double column

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": TXT2, "axes.titlecolor": TXT1, "text.color": TXT1, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": TXT2, "ytick.labelcolor": TXT1, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 150, "axes.titlelocation": "left", "axes.titlepad": 4})


# ---- helpers ----------------------------------------------------------------------------------------------------
def load_bench():
    b = pd.concat([pd.read_csv(f) for f in sorted((SIM / "evalbench_runs").glob("*.csv"))], ignore_index=True)
    b = b[b.policy != "clinician"].copy()
    b["fam"], b["grp"] = b.policy.map(FAM), b.policy.map(GRP)
    b["lowtime"] = b.scenario.str.contains("lowtime")
    for c in ("est_gain", "se_gain", "true_gain"):
        b[c] = 100 * b[c]                                         # percentage points from here on
    return b


def panel(ax, letter, x=-0.02, y=1.0, fig=None):
    """Bold lowercase panel letter at the top-left corner of the axes' bounding box (figure coordinates)."""
    fig = fig or ax.figure
    bb = ax.get_position()
    fig.text(bb.x0 + x, bb.y1 + 0.01 + (y - 1.0), letter, fontsize=9, fontweight="bold", va="bottom", ha="right")


def policy_axis(ax, labels=True):
    ax.set_ylim(YPOL[-1] + 0.6, YPOL[0] - 0.6)
    ax.set_yticks(YPOL)
    ax.set_yticklabels([POL_LABEL[p] for p in POL] if labels else [])
    ax.spines["left"].set_visible(False)


def fam_marker_labels(ax, x):
    """Family marker beside each policy name (axes x coordinate x, outside the plot)."""
    for p, y in zip(POL, YPOL):
        ax.plot([x], [y], marker=FAM_MK[FAM[p]], ms=3.6, color=FAM_COL[FAM[p]], mec=SURF, mew=0.4, clip_on=False,
                transform=ax.get_yaxis_transform(), ls="none")


def fam_handles(hollow=False, short=False, names=None):
    names = names or FAM_LAB
    h = [Line2D([], [], ls="none", marker=FAM_MK[f], ms=4, color=FAM_COL[f], mec=SURF, mew=0.4, label=names[f])
         for f in FAM_COL]
    if hollow:
        h += [Line2D([], [], ls="none", marker="o", ms=4, color=TXT2, mec=TXT2,
                     label="Original" if short else "Original scenarios"),
              Line2D([], [], ls="none", marker="o", ms=4, mfc=SURF, mec=TXT2, mew=0.8,
                     label="Realistic timing" if short else "Realistic-timing scenarios")]
    return h


def cell_text_color(rgba):
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    return SURF if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.30 else TXT1


def save(fig, name, data=None):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    if data is not None:
        data.to_csv(OUT / f"{name}_data.csv", index=False, float_format="%.4g")
    print(f"   wrote {name}")


def rates(h):
    lo, hi = h.est_gain - 1.96 * h.se_gain, h.est_gain + 1.96 * h.se_gain
    ok = h.se_gain.notna()
    sig = (lo > 0) & ok
    neg, pos = h.true_gain <= 0, h.true_gain > 0
    return dict(cover=100 * ((lo <= h.true_gain) & (h.true_gain <= hi))[ok].mean() if ok.any() else np.nan,
                spurious=100 * sig[neg].mean() if neg.any() else np.nan, n_neg=int(neg.sum()),
                missed=100 * (~sig)[pos].mean() if pos.any() else np.nan, n_pos=int(pos.sum()), k=len(h))


def ranking(g):
    """Per replicate over the 10 policies plus the clinician: Spearman, regret and whether the top-ranked policy is
    truly worse than the clinician (same definitions as run_evalbench / evalbench_pooled)."""
    out = []
    for (sc, dr), h in g.groupby(["scenario", "draw"]):
        if h.est.isna().any() or len(h) < len(POL):
            continue
        v = np.append(h.est.to_numpy(), h.est.iloc[0] - h.est_gain.iloc[0] / 100)
        tv = np.append(h.truth.to_numpy(), h.truth.iloc[0] - h.true_gain.iloc[0] / 100)
        j = int(np.nanargmax(v))
        out.append(dict(scenario=sc, draw=dr, spearman=pd.Series(v).corr(pd.Series(tv), method="spearman"),
                        regret=100 * (tv.max() - tv[j]), worse=100.0 * (tv[j] < tv[-1])))
    return pd.DataFrame(out)


# ---- Fig. 2: what the learned policies do --------------------------------------------------------------------------
def fig2(b):
    g = b[(b.n == NFULL) & (b.estimator == "WIS")]                # policy-level columns repeat across estimators
    tg = g.groupby(["policy", "scenario"]).true_gain.mean().unstack().loc[POL, SCEN]
    fig = plt.figure(figsize=(W2, 78 * MM))
    axa = fig.add_axes([0.135, 0.25, 0.36, 0.58])
    axb = fig.add_axes([0.55, 0.25, 0.205, 0.58])
    axc = fig.add_axes([0.785, 0.25, 0.205, 0.58])
    # a: diverging heatmap of the true gain
    xs = np.array([0, 1, 2, 3, 4.35, 5.35])
    norm = Normalize(-10, 10)
    for i, p in enumerate(POL):
        for j, s in enumerate(SCEN):
            v = tg.loc[p, s]
            col = DIV(norm(v))
            axa.add_patch(Rectangle((xs[j] - 0.47, YPOL[i] - 0.45), 0.94, 0.9, color=col, lw=0))
            axa.text(xs[j], YPOL[i], f"{v:+.1f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6,
                     color=cell_text_color(col))
    axa.set_xlim(-0.55, xs[-1] + 0.55)
    policy_axis(axa)
    axa.tick_params(axis="y", pad=10)
    fam_marker_labels(axa, -0.022)
    axa.set_xticks(xs)
    axa.set_xticklabels([SCEN_LABEL[s].replace("-", "-\n", 1) for s in SCEN], rotation=30, ha="left",
                        rotation_mode="anchor", linespacing=1.0)      # two lines: long names would reach panel b
    axa.xaxis.tick_top()
    axa.tick_params(axis="x", length=0, pad=2)
    axa.spines["bottom"].set_visible(False)
    axa.spines["top"].set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV)
    cax = fig.add_axes([0.20, 0.085, 0.26, 0.026])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both", ticks=[-10, -5, 0, 5, 10])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, color=AXIS, labelsize=6)
    cb.set_label("True gain over clinicians (pp)", fontsize=6.5, color=TXT2, labelpad=2)
    panel(axa, "a", x=-0.115, y=1.10)
    yb = YPOL[-1] + 0.75                                          # scenario-set brackets under the heatmap
    for a, z, text in ((xs[0], xs[3], "Original scenarios"), (xs[4], xs[5], "Realistic timing")):
        axa.plot([a - 0.45, z + 0.45], [yb, yb], color=AXIS, lw=0.6, clip_on=False)
        axa.text((a + z) / 2, yb + 0.25, text, ha="center", va="top", fontsize=6.5, color=TXT2)
    # b, c: ESS and agreement, median and IQR over replicates
    rows = []
    for ax, col, xlab in ((axb, "ess", "Effective sample size"), (axc, "agree", "Agreement with observed care (%)")):
        for low, dy in ((False, -0.17), (True, 0.17)):
            h = g[g.lowtime == low]
            q = h.groupby("policy")[col].quantile([0.25, 0.5, 0.75]).unstack().loc[POL]
            if col == "agree":
                q = 100 * q
            for i, p in enumerate(POL):
                c = FAM_COL[FAM[p]]
                ax.plot([q.loc[p, 0.25], q.loc[p, 0.75]], [YPOL[i] + dy] * 2, color=c, lw=1.0, solid_capstyle="round")
                ax.plot([q.loc[p, 0.5]], [YPOL[i] + dy], marker=FAM_MK[FAM[p]], ms=3.8, mfc=SURF if low else c, mec=c,
                        mew=0.8 if low else 0.4, ls="none", zorder=3)
                rows.append(dict(panel="b" if col == "ess" else "c", measure=col, policy=p,
                                 scenarios="realistic timing" if low else "original", q25=q.loc[p, 0.25],
                                 median=q.loc[p, 0.5], q75=q.loc[p, 0.75]))
        policy_axis(ax, labels=False)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel(xlab)
    axb.set_xscale("log")
    axb.set_xlim(15, 2500)
    axb.set_xticks([20, 100, 500, 2000])
    axb.set_xticklabels(["20", "100", "500", "2,000"])
    axb.minorticks_off()
    axc.set_xlim(0, 80)
    panel(axb, "b", x=-0.005, y=1.10)
    panel(axc, "c", x=-0.005, y=1.10)
    fig.legend(handles=fam_handles(hollow=True, short=True), loc="lower left", bbox_to_anchor=(0.535, 0.0), ncol=3,
               handletextpad=0.3, columnspacing=0.9, fontsize=6.2)
    tgl = tg.reset_index().melt(id_vars="policy", var_name="scenario", value_name="true_gain_pp")
    tgl["panel"] = "a"
    save(fig, "fig2", pd.concat([tgl, pd.DataFrame(rows)], ignore_index=True))


# ---- Fig. 3: concordance analysis and ranking -----------------------------------------------------------------------
def fig3(b):
    g = b[b.n == NFULL]
    fig = plt.figure(figsize=(W2, 72 * MM))
    axa = fig.add_axes([0.065, 0.16, 0.27, 0.72])
    axb = fig.add_axes([0.505, 0.16, 0.215, 0.72])
    axc = fig.add_axes([0.765, 0.16, 0.215, 0.72])
    h = g[g.estimator == "CONC"]
    lim_x, lim_y = (-13, 14), (-42, 16)
    axa.axhline(0, color=AXIS, lw=0.6, zorder=0)
    axa.axvline(0, color=AXIS, lw=0.6, zorder=0)
    axa.plot([-13, 14], [-13, 14], color=TXT2, lw=0.7, zorder=1)
    axa.text(10.5, 12.3, "y = x", fontsize=6, color=TXT2, ha="right", va="bottom", rotation=0)
    for f in FAM_COL:
        hh = h[h.fam == f]
        axa.scatter(hh.true_gain, hh.est_gain, s=9, marker=FAM_MK[f], c=FAM_COL[f], edgecolors=SURF, linewidths=0.3,
                    alpha=0.85, zorder=2)
    # selective direct labels at the cluster centroids
    c = h[h.policy.isin(["fqi_cql", "fqi_bcq"]) & ~h.lowtime][["true_gain", "est_gain"]].mean()
    axa.annotate("Withholding\n(" + lab("fqi_cql", "fqi_bcq") + ")", xy=(c.true_gain, c.est_gain),
                 xytext=(c.true_gain - 1.0, c.est_gain + 9),
                 fontsize=6, color=TXT1, ha="center", va="center",
                 arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.5, shrinkA=1, shrinkB=3))
    for pol, ytxt in (("deadline_6h_A", -14.0), ("forced_s0_A", -26.0)):  # leader to the Comorbidity cluster
        hp = h[(h.policy == pol) & h.scenario.isin(["mc_mid", "mc_high"])]
        axa.annotate(lab(pol), xy=(hp.true_gain.min() - 0.3, hp.est_gain.median()), xytext=(-2.0, ytxt), fontsize=6,
                     color=TXT1, ha="right", va="center",
                     arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.5, shrinkA=1, shrinkB=1))
    axa.set_xlim(*lim_x)
    axa.set_ylim(*lim_y)
    axa.set_xlabel("True gain over clinicians (pp)")
    axa.set_ylabel("Estimated gain, concordance analysis (pp)")
    axa.tick_params(axis="y", labelcolor=TXT2, length=2.5)
    axa.spines["left"].set_visible(True)
    axa.legend(handles=fam_handles(names={**FAM_LAB, "class": "Class at start"}), loc="lower left",
               handletextpad=0.2, borderaxespad=0.3, fontsize=6, labelspacing=0.3)
    panel(axa, "a", x=-0.03, y=1.04)
    # b, c: ranking metrics by estimator
    rk = []
    for e in EST:
        for low in (False, True):
            r = ranking(g[(g.estimator == e) & (g.lowtime == low)])
            r["estimator"], r["lowtime"] = e, low
            rk.append(r)
    rk = pd.concat(rk, ignore_index=True)
    summ = rk.groupby(["estimator", "lowtime"]).agg(spearman_mean=("spearman", "mean"),
                                                    spearman_q25=("spearman", lambda s: s.quantile(0.25)),
                                                    spearman_q75=("spearman", lambda s: s.quantile(0.75)),
                                                    worse_pct=("worse", "mean"), regret_mean=("regret", "mean"),
                                                    replicates=("worse", "size")).reset_index()
    for ax, col in ((axb, "spearman"), (axc, "worse")):
        for low, dy in ((False, -0.16), (True, 0.16)):
            s = summ[summ.lowtime == low].set_index("estimator").loc[EST]
            y = YEST + dy
            if col == "spearman":
                ax.hlines(y, s.spearman_q25, s.spearman_q75, color=TXT1, lw=0.9)
                x = s.spearman_mean
            else:
                x = s.worse_pct
            ax.plot(x, y, "o", ms=3.6, mfc=SURF if low else TXT1, mec=TXT1, mew=0.8 if low else 0.4, ls="none",
                    zorder=3)
        ax.set_ylim(YEST[-1] + 0.6, YEST[0] - 0.6)
        ax.set_yticks(YEST)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axb.set_yticklabels([EST_LAB[e] for e in EST])
    axc.set_yticklabels([])
    axb.axvline(0, color=AXIS, lw=0.6, zorder=0)
    axb.set_xlim(-1, 1)
    axb.set_xticks([-1, -0.5, 0, 0.5, 1])
    axb.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    axb.set_xlabel("Spearman correlation with true values")
    axc.set_xlim(-2, 102)
    axc.set_xlabel("Top-ranked policy worse than\nclinicians (% of replicates)")
    leg = [Line2D([], [], ls="none", marker="o", ms=4, color=TXT1, label="Original scenarios"),
           Line2D([], [], ls="none", marker="o", ms=4, mfc=SURF, mec=TXT1, mew=0.8, label="Realistic timing")]
    axc.legend(handles=leg, loc="lower right", handletextpad=0.2, borderaxespad=0.1, fontsize=6)
    panel(axb, "b", x=-0.095, y=1.04)
    panel(axc, "c", x=-0.005, y=1.04)
    save(fig, "fig3", summ)


# ---- Fig. 4: interval coverage, false benefit claims and missed benefit -------------------------------------------
def refit_rows():
    f = SIM / "robust_fqe.csv"
    if not f.exists():
        return None
    rob = pd.read_csv(f)
    if rob[["scenario", "draw"]].drop_duplicates().shape[0] < 60:
        print(f"   refit bootstrap incomplete ({rob[['scenario', 'draw']].drop_duplicates().shape[0]} of 60 tasks); "
              "Fig. 4 drawn without refit rows")
        return None
    return rob


def fig4(b):
    COLS = [("cover", g) for g, _ in GROUPS] + [("spurious", g) for g, _ in GROUPS[:2]] + \
           [("missed", g) for g, _ in GROUPS]
    HEAD = {"cover": "Interval coverage (nominal 95%)", "spurious": "False benefit claims",
            "missed": "Missed benefit"}
    rob = refit_rows()
    est, yest = EST, YEST
    if rob is not None:                                       # refit-bootstrap FQE rows (n = 9,126 only)
        r = rob[["scenario", "draw", "policy", "estimator", "se_gain_refit"]].copy()
        f = b[(b.n == NFULL) & b.estimator.isin(REFIT)].merge(r, on=["scenario", "draw", "policy", "estimator"])
        f["se_gain"], f["estimator"] = 100 * f.se_gain_refit, f.estimator + "_refit"
        b = pd.concat([b, f.drop(columns="se_gain_refit")], ignore_index=True)
        est, yest = EST_R, YEST_R
    blocks = [("a", "Original scenarios, n = 9,126", b[(b.n == NFULL) & ~b.lowtime], est, yest),
              ("b", "Original scenarios, n = 3,000", b[(b.n == NSMALL) & ~b.lowtime], EST, YEST),
              ("c", "Realistic-timing scenarios, n = 9,126", b[(b.n == NFULL) & b.lowtime], est, yest)]
    xs = np.array([0, 1, 2, 3, 4.4, 5.4, 6.8, 7.8, 8.8, 9.8])
    UNIT, TOP, GAP, BOT = 3.1, 14.4, 18.5, 17.0               # mm per row unit; margins between blocks
    hts = [(ys[-1] + 1.2) * UNIT for *_, ys in blocks]
    H = TOP + sum(hts) + 2 * GAP + BOT
    fig = plt.figure(figsize=(W2, H * MM))
    norm = Normalize(0, 100)
    rows = []
    ytop = H - TOP
    for (letter, title, g, el, ys), h in zip(blocks, hts):
        y0 = ytop - h
        ax = fig.add_axes([0.16, y0 / H, 0.80, h / H])
        for i, e in enumerate(el):
            for j, (m, gr) in enumerate(COLS):
                r = rates(g[(g.estimator == e) & (g.grp == gr)])
                v, den = r[m], (r["n_neg"] if m == "spurious" else r["n_pos"] if m == "missed" else r["k"])
                rows.append(dict(panel=letter, block=title, estimator=e, metric=m, group=gr, value_pct=v,
                                 denominator=den))
                if np.isnan(v):
                    ax.add_patch(Rectangle((xs[j] - 0.47, ys[i] - 0.45), 0.94, 0.9, color="#f5f5f5", lw=0))
                    ax.text(xs[j], ys[i], "\u2013", ha="center", va="center", fontsize=6, color=TXT2)
                    continue
                col = SEQ(norm(v))
                ax.add_patch(Rectangle((xs[j] - 0.47, ys[i] - 0.45), 0.94, 0.9, color=col, lw=0))
                ax.text(xs[j], ys[i], f"{v:.0f}", ha="center", va="center", fontsize=6, color=cell_text_color(col))
        ax.set_xlim(-0.55, xs[-1] + 0.55)
        ax.set_ylim(ys[-1] + 0.6, ys[0] - 0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels([EST_LAB[e] for e in el])
        ax.set_xticks(xs)
        ax.set_xticklabels([dict(GROUPS)[gr] for _, gr in COLS])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=1.5, labelcolor=TXT1)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for m, (a, z) in (("cover", (0, 3)), ("spurious", (4, 5)), ("missed", (6, 9))):
            ax.text((xs[a] + xs[z]) / 2, -2.25, HEAD[m], ha="center", va="bottom", fontsize=6.5, color=TXT2)
            ax.plot([xs[a] - 0.45, xs[z] + 0.45], [-1.85, -1.85], color=AXIS, lw=0.6, clip_on=False)
        for j, (_, gr) in enumerate(COLS):                       # family marker under each group header
            f = GRP_FAM[gr]
            ax.plot([xs[j]], [ys[-1] + 0.95], marker=FAM_MK[f], ms=3.2, color=FAM_COL[f], mec=SURF, mew=0.4,
                    clip_on=False, ls="none")
        fig.text(0.015, (y0 + h + 9.2) / H, letter, fontsize=9, fontweight="bold", va="bottom", ha="left")
        fig.text(0.04, (y0 + h + 9.6) / H, title, fontsize=7, va="bottom", ha="left")
        ytop = y0 - GAP
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ)
    cax = fig.add_axes([0.40, 8.8 / H, 0.32, 2.05 / H])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, color=AXIS, labelsize=6)
    cb.set_label("% of evaluations", fontsize=6.5, color=TXT2, labelpad=2)
    fig.legend(handles=fam_handles(), loc="lower left", bbox_to_anchor=(0.02, 4.5 / H), ncol=1, handletextpad=0.3,
               fontsize=6, labelspacing=0.3)
    save(fig, "fig4", pd.DataFrame(rows))
    return rob


# ---- Fig. 5: evaluability against attainable gain ----------------------------------------------------------------
def fig5(b):
    g = b[b.n == NFULL]
    fig = plt.figure(figsize=(W2, 70 * MM))
    axa = fig.add_axes([0.07, 0.19, 0.25, 0.70])
    axb = fig.add_axes([0.40, 0.19, 0.25, 0.70])
    axc = fig.add_axes([0.73, 0.19, 0.25, 0.70])
    # a: DR-hgb half-width against ESS
    h = g[g.estimator == "DR_hgb"].copy()
    h["hw"] = 1.96 * h.se_gain
    for f in FAM_COL:
        hh = h[h.fam == f]
        axa.scatter(hh.ess, hh.hw, s=8, marker=FAM_MK[f], c=FAM_COL[f], edgecolors=SURF, linewidths=0.3, alpha=0.85,
                    zorder=2)
    ok = (h.ess > 0) & (h.hw > 0)
    c0 = np.median(np.log(h.hw[ok]) + 0.5 * np.log(h.ess[ok]))
    xx = np.array([12, 3000])
    axa.plot(xx, np.exp(c0) * xx ** -0.5, color=TXT2, lw=0.7, zorder=1)
    axa.legend(handles=[Line2D([], [], color=TXT2, lw=0.7, label="Slope \u22121/2")], loc="lower left",
               handlelength=1.6, handletextpad=0.4, borderaxespad=0.3, fontsize=6)
    axa.set_xscale("log")
    axa.set_yscale("log")
    axa.set_xlim(12, 3000)
    axa.set_ylim(0.5, 60)
    axa.set_xticks([20, 100, 1000])
    axa.set_xticklabels(["20", "100", "1,000"])
    axa.set_yticks([1, 2, 5, 10, 20, 50])
    axa.set_yticklabels(["1", "2", "5", "10", "20", "50"])
    axa.minorticks_off()
    axa.set_xlabel("Effective sample size")
    axa.set_ylabel("DR-hgb 95% interval half-width (pp)")
    axa.tick_params(axis="y", labelcolor=TXT2, length=2.5)
    axa.grid(True)
    axa.set_axisbelow(True)
    panel(axa, "a", x=-0.035, y=1.03)
    # b: true gain against ESS, policy medians, original -> realistic timing
    rows = []
    for p in POL:
        pts = []
        for low in (False, True):
            hp = h[(h.policy == p) & (h.lowtime == low)]
            pts.append((hp.true_gain.mean(), hp.ess.median()))
            rows.append(dict(panel="b", policy=p, scenarios="realistic timing" if low else "original",
                             true_gain_mean_pp=hp.true_gain.mean(), ess_median=hp.ess.median()))
        f = FAM[p]
        axb.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=AXIS, lw=0.7, zorder=1)
        axb.plot([pts[0][0]], [pts[0][1]], marker=FAM_MK[f], ms=4.2, color=FAM_COL[f], mec=SURF, mew=0.4, ls="none",
                 zorder=3)
        axb.plot([pts[1][0]], [pts[1][1]], marker=FAM_MK[f], ms=4.2, mfc=SURF, mec=FAM_COL[f], mew=0.9, ls="none",
                 zorder=3)
    orig = {x["policy"]: x for x in rows if x["scenarios"] == "original"}
    withhold = "Withholding\n(" + lab("fqi_cql", "fqi_bcq") + ")"
    for text, pols, dx, fy, ha in ((withhold, ["fqi_cql", "fqi_bcq"], 0.0, 0.62, "center"),
                                   ("Class at start", ["natpol_q", "natpol_bcq", "best_single"], 0.9, 1.0, "left"),
                                   (lab("t4_ice", "fqi_lin"), ["t4_ice", "fqi_lin"], -0.6, 0.70, "center"),
                                   (lab("deadline_6h_A", "forced_s0_A", sep=",\n"),
                                    ["deadline_6h_A", "forced_s0_A"], -0.2, 2.05, "center")):
        x = np.mean([orig[p]["true_gain_mean_pp"] for p in pols]) + dx
        y = np.exp(np.mean([np.log(orig[p]["ess_median"]) for p in pols])) * fy
        axb.text(x, y, text, fontsize=6, ha=ha, va="center", color=TXT1, linespacing=1.0)
    axb.annotate(lab("fqi_deep"), xy=(orig["fqi_deep"]["true_gain_mean_pp"], orig["fqi_deep"]["ess_median"] * 1.06),
                 xytext=(5.4, 75), fontsize=6, ha="center", va="center", color=TXT1,
                 arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.5, shrinkA=1, shrinkB=2))
    axb.axvline(0, color=AXIS, lw=0.6, zorder=0)
    axb.set_yscale("log")
    axb.set_ylim(15, 2500)
    axb.set_yticks([20, 50, 100, 200, 500, 1000, 2000])
    axb.set_yticklabels(["20", "50", "100", "200", "500", "1,000", "2,000"])
    axb.minorticks_off()
    axb.set_xlim(-10, 12)
    axb.set_xlabel("True gain over clinicians (pp)")
    axb.set_ylabel("Effective sample size (median)")
    axb.tick_params(axis="y", labelcolor=TXT2, length=2.5)
    axb.grid(True)
    axb.set_axisbelow(True)
    panel(axb, "b", x=-0.035, y=1.03)
    # c: share of evaluations in which DR-hgb detects the gain, by policy x scenario
    for (p, sc), hp in h.groupby(["policy", "scenario"]):
        f, low = FAM[p], "lowtime" in sc
        det = 100 * ((hp.est_gain - hp.hw) > 0).mean()
        tgm = hp.true_gain.mean()
        rows.append(dict(panel="c", policy=p, scenario=sc, true_gain_mean_pp=tgm, dr_detect_pct=det,
                         replicates=len(hp)))
        axc.plot([tgm], [det], marker=FAM_MK[f], ms=3.8, mfc=SURF if low else FAM_COL[f], mec=FAM_COL[f] if low else SURF,
                 mew=0.8 if low else 0.4, ls="none", alpha=0.95, zorder=3)
    axc.axvline(0, color=AXIS, lw=0.6, zorder=0)
    axc.set_xlim(-10, 13)
    axc.set_ylim(-3, 103)
    axc.set_xlabel("True gain over clinicians (pp)")
    axc.set_ylabel("DR-hgb detects the gain (% of replicates)")
    axc.tick_params(axis="y", labelcolor=TXT2, length=2.5)
    axc.grid(True)
    axc.set_axisbelow(True)
    axc.legend(handles=fam_handles(hollow=True), loc="upper left", handletextpad=0.2, borderaxespad=0.2, fontsize=5.8,
               labelspacing=0.3)
    panel(axc, "c", x=-0.035, y=1.03)
    save(fig, "fig5", pd.DataFrame(rows))


# ---- Fig. 6: MIMIC-IV ---------------------------------------------------------------------------------------------
def fig6():
    r = pd.read_csv(HOME / "evalbench_real.csv")
    ests = ["CONC", "CONC_ADJ", "WIS", "FQE_hgb", "DR_hgb"]
    f = HOME / "robust_fqe_real.csv"                           # refit-bootstrap FQE intervals (section 11.13)
    if f.exists():
        rb = pd.read_csv(f)[["seed", "policy", "estimator", "se_gain_refit"]]
        rr = r[r.estimator.isin(["FQE_hgb", "FQE_deep"])].merge(rb, on=["seed", "policy", "estimator"])
        rr["se_gain"], rr["estimator"] = rr.se_gain_refit, rr.estimator + "_refit"
        r = pd.concat([r, rr.drop(columns="se_gain_refit")], ignore_index=True)
        ests = ["CONC", "CONC_ADJ", "WIS", "FQE_hgb", "FQE_hgb_refit", "FQE_deep_refit", "DR_hgb"]
    for c in ("est_gain", "se_gain"):
        r[c] = 100 * r[c]
    LIM = 15
    fig = plt.figure(figsize=(W2, 92 * MM))
    seeds = sorted(r.seed.unique())
    off = np.linspace(-0.3, 0.3, len(seeds))
    x0, gap = 0.115, 0.010
    wd = (0.978 - x0 - (len(ests) - 1) * gap) / len(ests)
    rows = []
    for k, e in enumerate(ests):
        ax = fig.add_axes([x0 + k * (wd + gap), 0.17, wd, 0.72])
        h = r[r.estimator == e].set_index(["policy", "seed"])
        ax.axvline(0, color=AXIS, lw=0.6, zorder=0)
        for i, p in enumerate(POL):
            c, mk = FAM_COL[FAM[p]], FAM_MK[FAM[p]]
            for s, dy in zip(seeds, off):
                est, se = h.loc[(p, s), "est_gain"], h.loc[(p, s), "se_gain"]
                lo, hi = est - 1.96 * se, est + 1.96 * se
                rows.append(dict(estimator=e, policy=p, split=int(s), est_gain_pp=est, lo_pp=lo, hi_pp=hi))
                y = YPOL[i] + dy
                if np.isfinite(lo):
                    ax.plot([max(lo, -LIM), min(hi, LIM)], [y, y], color=c, lw=0.7, solid_capstyle="butt", zorder=2)
                    for end, side in ((lo, -1), (hi, 1)):
                        if side * end > LIM:
                            ax.plot([side * LIM], [y], marker=">" if side > 0 else "<", ms=2.6, color=c, mew=0,
                                    ls="none", clip_on=False, zorder=3)
                if abs(est) <= LIM:
                    ax.plot([est], [y], marker=mk, ms=2.6, color=c, mec=SURF, mew=0.3, ls="none", zorder=4)
                else:
                    ax.plot([np.sign(est) * LIM], [y], marker=mk, ms=2.6, mfc=SURF, mec=c, mew=0.6, ls="none",
                            clip_on=False, zorder=4)
        policy_axis(ax, labels=(k == 0))
        if k == 0:
            ax.tick_params(axis="y", pad=9)
            fam_marker_labels(ax, -0.06)
        ax.set_xlim(-LIM, LIM)
        ax.set_xticks([-10, 0, 10])
        ax.set_xticklabels(["−10", "0", "10"])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        two = {"CONC_ADJ": "Concordance\nadjusted", "FQE_hgb_refit": "FQE-hgb\nrefit", "FQE_deep_refit": "FQE-deep\nrefit"}
        ax.set_title(two.get(e, EST_LAB[e]), fontsize=7, loc="center", linespacing=1.1)
        if k == len(ests) // 2:
            ax.set_xlabel("Estimated gain over clinicians, MIMIC-IV (pp)")
    hand = fam_handles() + [Line2D([], [], color=TXT2, lw=0.7, marker=">", ms=3, mew=0,
                                   label="Interval truncated at \u00b115 pp"),
                            Line2D([], [], ls="none", marker="o", ms=3.4, mfc=SURF, mec=TXT2, mew=0.7,
                                   label="Point estimate beyond \u00b115 pp")]
    fig.legend(handles=hand, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=5, handletextpad=0.3,
               columnspacing=1.0, fontsize=6.2)
    save(fig, "fig6", pd.DataFrame(rows))


def main():
    b = load_bench()
    fig2(b)
    fig3(b)
    fig4(b)
    fig5(b)
    fig6()


if __name__ == "__main__":
    main()
