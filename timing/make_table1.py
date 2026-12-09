"""Table 1 (scenarios): design parameters and calibration achieved. Aggregate statistics only.

For each scenario: pathogen-type model, confounding (gamma, gamma_c), pathogen-growth multiplier m, and, averaged over
the ten factual draws used in the benchmark, the share treated within 48 h, 48-h and 30-day mortality, the class
shares among starters, and the true gain of forced_s0_A (start everyone at t0
with class A). Prints a Markdown table (TeX math in $...$, which pandoc turns into Word equations).
"""
import json

import numpy as np
import pandas as pd

from semisynth_lowtime import META
from semisynth_timing import SIM, K
from sim_policy import SCEN
from labels import SCEN_LABEL

ROWS = [("mc_mid", "Comorbidity, ventilation", "Mid (0.35, 0.5)"),
        ("mc_high", "Comorbidity, ventilation", "High (0.7, 1.0)"),
        ("het_high", r"Nonlinear pre-$t_0$ patternsᵃ", "High (0.7, 1.0)"),
        ("lin_high", r"Linear pre-$t_0$ summariesᵃ", "High (0.7, 1.0)"),
        ("mc_lowtime", "Comorbidity, ventilation", "High (0.7, 1.0)"),
        ("het_lowtime", r"Nonlinear pre-$t_0$ patternsᵃ", "High (0.7, 1.0)")]
DRAWS = 10
WIDTHS = (18, 21, 13, 6, 9, 11, 13, 9)      # relative column widths (pandoc reads the dashes)
REAL = ("55.3", "4.1", "23.6", "35/16/22/22/5")         # MIMIC-IV cohort (start before 48 h, as in the scenarios; Supplementary Table 5)


def main():
    meta = json.loads(META.read_text())
    runs = SIM / "evalbench_runs"
    out = ["| Scenario | Pathogen type depends on | Confounding | $m$ | Treated ≤ 48 h, % | "
           "Death ≤ 48 h / 30 days, % | Class A/B/C/D/E, % | Gain of forced start, pp |",
           "|" + "|".join("-" * w for w in WIDTHS) + "|"]
    for scen, path, conf in ROWS:
        assert tuple(float(v) for v in conf.split("(")[1].rstrip(")").split(",")) == tuple(SCEN[scen]), scen
        z = np.load(SIM / f"{scen}.npz")
        st, cls, dth, y = (z[k][:DRAWS] for k in ("start", "cls", "death", "surv30"))
        tr = 100 * (st < K).mean()
        d48 = 100 * (dth <= K - 1).mean()
        d30 = 100 * (1 - y.mean())
        s = (st < K) & (cls >= 0)
        sh = [100 * (cls[s] == c).mean() for c in range(5)]
        b = pd.concat([pd.read_csv(runs / f"{scen}_{d}_n9126.csv") for d in range(DRAWS)])
        b = b[b.estimator == "DR_lin"]
        gain = 100 * b[b.policy == "forced_s0_A"].true_gain.mean()
        m = f"{meta[scen]['m']:.3f}" if scen in meta else "1"
        out.append(f"| {SCEN_LABEL[scen]} | {path} | {conf.split()[0]} | {m} | {tr:.1f} | {d48:.1f} / {d30:.1f} | "
                   f"{'/'.join(f'{v:.0f}' for v in sh)} | {gain:+.1f} |")
    out.append(f"| Real cohort | – | – | – | {REAL[0]} | {REAL[1]} / {REAL[2]} | {REAL[3]} | – |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
