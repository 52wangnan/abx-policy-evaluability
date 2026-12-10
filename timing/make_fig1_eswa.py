"""Fig. 1 of the ESWA manuscript: the npj schematic (make_fig1.py, left unchanged) with observed severity written
X_k, because Y denotes the 30-day outcome in the ESWA problem formulation (Section 3.1), and the two halves
named as in the text (learning half, evaluation half) rather than A and B, which are regimen classes.

    cd code/timing && ~/.venvs/mimic/bin/python make_fig1_eswa.py
Output: 论文_ESWA/figures/fig1.{pdf,png}. Reads no data.
"""
import os
from pathlib import Path

os.environ["PAPER_DIR"] = str(Path(__file__).resolve().parents[2] / "论文_ESWA")   # read by make_figures at import

import make_fig1 as F                                                         # noqa: E402

_box = F.box


def box(ax, x, y, w, h, title, lines=(), **kw):
    lines = [ln.replace("severity $Y_k$", "severity $X_k$")
             .replace("Half A: learn", "Learning half: learn")             # A-E are regimen classes
             .replace("Half B: estimate", "Evaluation half: estimate") for ln in lines]
    return _box(ax, x, y, w, h, title, lines, **kw)


if __name__ == "__main__":
    F.box = box
    F.main()
