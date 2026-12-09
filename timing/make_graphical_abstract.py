"""Graphical abstract for npj Digital Medicine (optional; shown under the Abstract on the journal website).

    ~/.venvs/mimic/bin/python code/timing/make_graphical_abstract.py
Journal specification: landscape, about 920 x 300 pixels, JPEG, PNG or SVG, at most 150 KB.
Output: 论文_可评估性/figures/graphical_abstract.{png,svg}. The numbers are the headline results stated in the
Abstract (no data are read). Colours and type follow Figs 1-6 (dataviz reference palette; text in text inks,
one accent colour for the benchmark).
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(os.environ.get("PAPER_DIR", Path(__file__).resolve().parents[2] / "论文_可评估性")) / "figures"
TXT1, TXT2, AXIS, ACCENT, ACCENT_BG = "#191919", "#666666", "#c2c2c2", "#257de0", "#eaf3fd"
W_PX, H_PX, DPI = 920, 300, 100

plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none"})

TILES = [
    ("Concordance analyses", "−0.79", "rank correlation with the truth:\nthe true ranking is reversed"),
    ("Fitted Q evaluation", "≈55%", "coverage of 95% intervals:\nranks well but overconfident"),
    ("Doubly robust estimators", "50–96%", "of true gains missed, although\ncoverage is about 95%"),
]


def box(ax, x, y, w, h, face, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=ax.transAxes,
                                facecolor=face, edgecolor=edge, linewidth=1.0))


def main():
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    ax.text(0.02, 0.92, "Can retrospective evaluation certify AI antibiotic policies for sepsis?", fontsize=12.5,
            fontweight="bold", color=TXT1, va="center", ha="left")

    # left: the benchmark
    box(ax, 0.02, 0.22, 0.27, 0.58, ACCENT_BG, ACCENT)
    ax.text(0.035, 0.72, "Known-truth benchmark", fontsize=10.5, fontweight="bold", color=TXT1, va="center")
    for y, t in [(0.60, "9,126 real ICU trajectories (MIMIC-IV)"), (0.50, "+ simulated infection and clinicians"),
                 (0.40, "= true value of any AI policy")]:
        ax.text(0.035, y, t, fontsize=9.2, color=TXT1, va="center")
    ax.text(0.035, 0.29, "10 AI policies · 14 evaluation methods", fontsize=8.6, color=TXT2, va="center")
    ax.add_artist(FancyArrowPatch((0.295, 0.51), (0.335, 0.51), transform=ax.transAxes, arrowstyle="-|>",
                                  mutation_scale=14, color=ACCENT, linewidth=1.6))

    # right: three headline results
    x0, w, gap = 0.345, 0.2, 0.015
    for i, (name, value, note) in enumerate(TILES):
        x = x0 + i * (w + gap)
        box(ax, x, 0.22, w, 0.58, "#ffffff", AXIS)
        ax.text(x + 0.012, 0.72, name, fontsize=9.6, fontweight="bold", color=TXT1, va="center")
        ax.text(x + 0.012, 0.535, value, fontsize=24, fontweight="bold", color=TXT1, va="center")
        ax.text(x + 0.012, 0.33, note, fontsize=8.6, color=TXT2, va="center", linespacing=1.25)

    ax.text(0.02, 0.10, "Evaluability depends on how far a policy departs from clinician timing; on MIMIC-IV, "
            "doubly robust estimators reproducibly certified no policy.",
            fontsize=9.2, color=TXT1, va="center", ha="left")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "graphical_abstract.png", dpi=DPI)
    fig.savefig(OUT / "graphical_abstract.svg")
    plt.close(fig)
    for ext in ("png", "svg"):
        f = OUT / f"graphical_abstract.{ext}"
        print(f"wrote {f.name}: {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
