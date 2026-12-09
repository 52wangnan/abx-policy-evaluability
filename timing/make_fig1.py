"""Fig. 1 of the evaluability manuscript: benchmark design (schematic; reads no data).

a, benchmark built on real ICU trajectories; b, policy execution gives each policy's true value; c, the ten policies
by family (colours as in Figs 2-6); d, the fourteen evaluation methods and how they are scored.
Output: 论文_可评估性/figures/fig1.{pdf,png}.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import make_figures as mf
from labels import lab                                    # readable names for the paper

plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold"})
W, H = 180, 120                                     # mm
FS_T, FS_B = 7, 6.3                                 # title and body font sizes (pt)
LH = 2.85                                           # body line height (mm)
GREY_F, GREY_E = "#f3f3f3", "#c9c9c9"
BLUE_F = "#e8f1fc"
TINT = {"replace": "#e9f2fc", "class": "#fdeee6", "early": "#e3f6f2"}


def box(ax, x, y, w, h, title, lines=(), fc=GREY_F, ec=GREY_E, tc=None, lw=0.6, color=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    if not title:                                    # untitled: centre the lines vertically
        top = y + h / 2 + (len(lines) - 1) * LH / 2
        for i, ln in enumerate(lines):
            ax.text(x + 1.8, top - i * LH, ln, fontsize=FS_B, va="center", color=color or mf.TXT1)
        return
    ty = y + h - 1.6
    if title:
        ax.text(x + 1.8, ty, title, fontsize=FS_T, fontweight="bold", va="top", color=tc or mf.TXT1)
        ty -= 3.4
    for i, ln in enumerate(lines):
        ax.text(x + 1.8, ty - i * LH, ln, fontsize=FS_B, va="top", color=mf.TXT1)


def arrow(ax, p0, p1, rad=0.0, color=None, lw=0.8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color or mf.TXT2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def panel(ax, x, y, letter, title):
    ax.text(x, y, letter, fontsize=9, fontweight="bold", va="top")
    ax.text(x + 4, y - 0.3, title, fontsize=FS_T, fontweight="bold", va="top")


def family(ax, x, y, w, h, fam, title, sub, items):
    ax.add_patch(Rectangle((x, y), w, h, fc=TINT[fam], ec="none"))
    ax.add_patch(Rectangle((x, y), 1.4, h, fc=mf.FAM_COL[fam], ec="none"))
    ax.plot([x + 4.0], [y + h - 3.0], marker=mf.FAM_MK[fam], ms=4, mfc=mf.FAM_COL[fam], mec=mf.SURF, mew=0.6)
    ax.text(x + 6.5, y + h - 1.4, title, fontsize=FS_T, fontweight="bold", va="top")
    ax.text(x + 6.5, y + h - 4.6, sub, fontsize=FS_B, va="top", color=mf.TXT2)
    for i, (name, desc) in enumerate(items):
        yy = y + h - 8.4 - i * LH
        ax.text(x + 6.5, yy, name, fontsize=FS_B, va="top", fontweight="bold")
        ax.text(x + 31.5, yy, desc, fontsize=FS_B, va="top")


def main():
    fig = plt.figure(figsize=(W * mf.MM, H * mf.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- a: benchmark construction -----------------------------------------------------------------------------
    panel(ax, 1, 119, "a", "A benchmark built on real ICU trajectories")
    bw, bh, by = 33.5, 17.5, 94
    xs = [2, 40, 78]
    box(ax, xs[0], by, bw, bh, "Real trajectories",
        ["MIMIC-IV, 9,126 ICU", "decision points", "covariates from −24 h to +48 h", "3-h steps, 16 decisions"])
    box(ax, xs[1], by, bw, bh, "Synthetic infection layer",
        ["latent infection, pathogen type", "burden $Z_k$ grows if uncovered",
         "severity $Y_k$ = SOFA$_k$ + burden", "drives treatment and death"], fc=BLUE_F, ec="#b6d5f8")
    box(ax, xs[2], by, bw, bh, "Simulated clinicians",
        ["start on observed severity,", "lactate, vasopressors, cultures", "choose class A–E", "calibrated to the cohort"])
    for x0 in xs[:2]:
        arrow(ax, (x0 + bw + 0.6, by + bh / 2), (x0 + bw + 4.0, by + bh / 2))
    yb = by - 3.2                                    # bracket joining the three generator components
    ax.plot([xs[0] + bw / 2, xs[2] + bw / 2], [yb, yb], color=mf.TXT2, lw=0.8)
    for x0 in xs:
        ax.plot([x0 + bw / 2, x0 + bw / 2], [yb, by - 0.6], color=mf.TXT2, lw=0.8)
    box(ax, 2, 66, 50, 17, "Factual datasets",
        ["6 scenarios × 10 draws", "n = 9,126, and a subsample of 3,000", "known truth for any policy"])
    arrow(ax, (xs[0] + bw / 2, yb), (xs[0] + bw / 2, 83.4))
    box(ax, 60, 75.5, 51.5, 7.5, None, ["Half A: learn the policies (c)"], fc=mf.SURF, ec=GREY_E)
    box(ax, 60, 66, 51.5, 7.5, None, ["Half B: estimate their value (d)"], fc=mf.SURF, ec=GREY_E)
    arrow(ax, (52.6, 77.5), (59.4, 79.2))
    arrow(ax, (52.6, 71.5), (59.4, 69.8))

    # ---- b: policy execution and ground truth ------------------------------------------------------------------
    panel(ax, 117, 119, "b", "Executing a policy gives its true value")
    bx, bw2 = 118, 50
    bh2 = 9.0
    ys = [102.5, 90.5, 78.5]
    box(ax, bx, ys[0], bw2, bh2, "Simulated patient at step $k$", ["burden, observed severity, alive"], fc=BLUE_F,
        ec="#b6d5f8")
    box(ax, bx, ys[1], bw2, bh2, "Features rebuilt", ["exactly as the analysis builds them"])
    box(ax, bx, ys[2], bw2, bh2, "Policy", ["wait, or start class A–E"])
    for y0 in ys[:2]:
        arrow(ax, (bx + bw2 / 2, y0 - 0.5), (bx + bw2 / 2, y0 - 2.5))
    arrow(ax, (bx + bw2 + 0.6, ys[2] + bh2 / 2), (bx + bw2 + 0.6, ys[0] + bh2 / 2), rad=0.62)
    ax.text(bx + bw2 + 4.6, (ys[2] + ys[0] + bh2) / 2, "next 3-h step", fontsize=FS_B, color=mf.TXT2, rotation=90,
            va="center", ha="center")
    box(ax, bx, 66, bw2 + 8, 9.0, None, ["True value: expected 30-day survival", "(common random numbers)"],
        fc="#0e3d7e", ec="#0e3d7e", color=mf.SURF)
    arrow(ax, (bx + bw2 / 2, ys[2] - 0.5), (bx + bw2 / 2, 75.6))

    # ---- c: policies -------------------------------------------------------------------------------------------
    panel(ax, 1, 59, "c", "Ten policies")
    family(ax, 2, 35.5, 85, 18.5, "replace", "Replace the clinician", "decide when to start and which class",
           [(lab("t4_ice"), r"T4-style regime chosen at $t_0$"), (lab("fqi_lin", "fqi_deep"), "fitted Q iteration"),
            (lab("fqi_cql", "fqi_bcq"), "conservative (CQL-, BCQ-style)")])
    family(ax, 2, 18.5, 85, 15.5, "class", "Class at the clinician's start", "keep the clinician's timing,"
           " choose the class",
           [(lab("natpol_q", "natpol_bcq"), "learned class recommendation"),
            (lab("best_single"), "one class for everyone")])
    family(ax, 2, 1.5, 85, 15.5, "early", "Early-start rules", "start class A early",
           [(lab("deadline_6h_A"), "class A at 6 h if not yet treated"),
            (lab("forced_s0_A"), r"class A for all at $t_0$ (reference)")])

    # ---- d: evaluation methods ---------------------------------------------------------------------------------
    panel(ax, 92, 59, "d", "Fourteen evaluation methods, scored against the truth")
    rows = [("Concordance", "raw; adjusted", "patients whose care agreed with the policy"),
            ("Importance sampling", "IS; WIS; PDWIS", "reweight the observed trajectories"),
            ("Fitted Q evaluation", "lin; hgb; deep", "model the policy's value"),
            ("Doubly robust", "DR and WDR: lin; hgb; deep", "weights plus an outcome model")]
    for i, (name, members, how) in enumerate(rows):
        y0 = 44.5 - i * 10.3
        ax.add_patch(Rectangle((93, y0), 85, 9.3, fc=GREY_F, ec="none"))
        ax.text(95, y0 + 7.6, name, fontsize=FS_T, fontweight="bold", va="top")
        ax.text(95, y0 + 4.2, how, fontsize=FS_B, va="top", color=mf.TXT2)
        ax.text(176, y0 + 7.6, members, fontsize=FS_B, va="top", ha="right")
    ax.text(93, 8.0, "Scored on bias, interval coverage, false and missed benefit, and ranking;",
            fontsize=FS_B, va="top")
    ax.text(93, 5.15, "then applied to MIMIC-IV in five random splits and read against these errors.",
            fontsize=FS_B, va="top")

    mf.save(fig, "fig1")


if __name__ == "__main__":
    main()
