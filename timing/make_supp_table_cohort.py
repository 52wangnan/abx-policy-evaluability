"""Supplementary Table 5: characteristics of the MIMIC-IV cohort, overall and by antibiotic start within 48 h.

    ~/.venvs/mimic/bin/python code/timing/make_supp_table_cohort.py
Aggregate statistics only. Counts of 1-9 are suppressed; when one stratum is suppressed, the other stratum of that
row is suppressed too, so that no small count can be recovered from the total. Categories are grouped so that no
category is small. Reads cohort.parquet and panel.parquet (local) with the feature definitions of the analysis
(last value in the 24 h before time zero), and the start step and initial regimen class from
analyze_multiclass_real.build_real. Writes 论文_可评估性/supplementary_table_cohort.md.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mimic"))
from safe import LOCAL_DIR, MIN_CELL  # noqa: E402

from analyze_multiclass_real import build_real  # noqa: E402
from estimators import K, PRE  # noqa: E402

D = LOCAL_DIR / "derived" / "timing"
OUT = Path(os.environ.get("PAPER_DIR", Path(__file__).resolve().parents[2] / "论文_可评估性")) / \
    "supplementary_table_cohort.md"
ADMISSION = [("Emergency", r"EMER"), ("Urgent", r"URGENT"), ("Observation", r"OBSERVATION"),
             ("Elective or same-day surgical", r"ELECTIVE|SURGICAL SAME DAY")]
UNITS = [("Medical and surgical (MICU/SICU)", r"MICU/SICU"), ("Medical (MICU)", r"\(MICU\)"),
         ("Neurological", r"NEURO"), ("Surgical or trauma (SICU, TSICU)", r"SICU"),
         ("Cardiac (CVICU, CCU)", r"CVICU|CCU")]                     # first matching rule wins
LABS = [("hr", "Heart rate, beats per min", 0), ("mbp_min", "Lowest mean arterial pressure, mmHg", 0),
        ("rr", "Respiratory rate, breaths per min", 0), ("temp_max", "Highest temperature, °C", 1),
        ("spo2_min", "Lowest oxygen saturation, %", 0), ("lactate", "Lactate, mmol/L", 1),
        ("wbc", "White cell count, ×10⁹/L", 1), ("creatinine", "Creatinine, mg/dL", 1),
        ("platelet", "Platelets, ×10⁹/L", 0)]
CLASSES = ["A, anti-MRSA and broad gram-negative", "B, broad gram-negative only", "C, anti-MRSA without broad "
           "gram-negative", "D, narrow β-lactam or fluoroquinolone", "E, other"]


def small(n):
    return 0 < n < MIN_CELL


def npct(mask, sel):
    n, d = int(mask[sel].sum()), int(sel.sum())
    return n, (f"{n:,} ({100 * n / d:.1f})" if d else "–")


def count_row(label, mask, cols):
    """n (%) in each column; complementary suppression across the two strata."""
    vals = [npct(mask, s) for s in cols]
    out = [v[1] for v in vals]
    if small(vals[0][0]):
        return [label] + [f"<{MIN_CELL}"] * 3
    if small(vals[1][0]) or small(vals[2][0]):
        out[1:] = [f"<{MIN_CELL}" if small(v[0]) else "suppressed" for v in vals[1:]]
    return [label] + out


def med_row(label, x, cols, dec):
    out = [label]
    for s in cols:
        v = x[s]
        v = v[np.isfinite(v)]
        f = f"{{:,.{dec}f}}"
        out.append(f"{f.format(np.median(v))} ({f.format(np.quantile(v, .25))}–{f.format(np.quantile(v, .75))})"
                   if len(v) >= MIN_CELL else "–")
    return out


def groups(series, rules, cols):
    s = series.astype(str).str.upper()
    lab = pd.Series("Other", index=s.index)
    for name, pat in reversed(rules):                              # later assignments win, so reverse
        lab[s.str.contains(pat, regex=True)] = name
    names = [n for n, _ in rules] + ["Other"]
    lab = lab.to_numpy()
    for n in names:                                                # fold small categories into Other
        if n != "Other" and any(small(int(((lab == n) & c).sum())) for c in cols):
            lab = np.where(lab == n, "Other", lab)
    return lab, [n for n in names if (lab == n).any()]


def main():
    coh = pd.read_parquet(D / "cohort.parquet").sort_values("stay_id").reset_index(drop=True)
    n, T = len(coh), K + PRE
    pan = pd.read_parquet(D / "panel.parquet").sort_values(["stay_id", "k"])
    assert len(pan) == n * T, "panel and cohort sizes differ"
    assert (pan.stay_id.to_numpy().reshape(n, T)[:, 0] == coh.stay_id.to_numpy()).all(), "panel order differs"
    r = build_real(outcome_days=30)
    assert len(r["y"]) == n, "analysis arrays and cohort sizes differ"
    started = r["start"] < K
    agree = (started == (coh.abx_h.to_numpy(float) < 3 * K)).mean()
    print(f"   start-status agreement between analysis arrays and cohort file: {100 * agree:.1f}%")

    raw, last = {}, {}
    for f in [c for c, _, _ in LABS] + ["sofa24", "ne_dose", "invasive_vent"]:
        a = pan[f].to_numpy(float).reshape(n, T)[:, :PRE]          # 24 h before time zero
        raw[f] = a
        last[f] = pd.DataFrame(a).ffill(axis=1).to_numpy()[:, -1]
    allp = np.ones(n, bool)
    cols = [allp, started, ~started]
    rows = []

    def section(title):
        rows.append([f"**{title}**", "", "", ""])

    section("Demographics and admission")
    rows.append(med_row("Age, years", coh.age.to_numpy(float), cols, 0))
    rows.append(count_row("Female", coh.female.to_numpy(bool), cols))
    rows.append(med_row("Charlson comorbidity index", coh.charlson.to_numpy(float), cols, 0))
    lab, names = groups(coh.admission_type, ADMISSION, cols)
    rows.append(["Admission type", "", "", ""])
    rows += [count_row(f"  {nm}", lab == nm, cols) for nm in names]
    lab, names = groups(coh.first_careunit, UNITS, cols)
    rows.append(["First ICU", "", "", ""])
    rows += [count_row(f"  {nm}", lab == nm, cols) for nm in names]
    rows.append(med_row("Time from ICU admission to time zero, h", coh.icu_to_t0_h.to_numpy(float), cols, 1))

    section("At time zero (last value in the preceding 24 h)")
    rows.append(med_row("SOFA score", last["sofa24"], cols, 0))
    miss = ~np.isfinite(raw["sofa24"]).any(1)
    if miss.sum() >= MIN_CELL:
        rows.append(count_row("  Not measured", miss, cols))
    rows.append(med_row("Highest SOFA score in the preceding 24 h", pd.DataFrame(raw["sofa24"]).max(axis=1)
                        .to_numpy(), cols, 0))
    rows.append(count_row("Vasopressor infusion", np.nan_to_num(last["ne_dose"]) > 0, cols))
    rows.append(count_row("Invasive ventilation", np.nan_to_num(last["invasive_vent"]) > 0, cols))
    missing = {}
    for f, label, dec in LABS:
        rows.append(med_row(label, last[f], cols, dec))
        miss = ~np.isfinite(raw[f]).any(1)
        missing[f] = miss
        if miss.sum() >= MIN_CELL:
            rows.append(count_row("  Not measured", miss, cols))
    rows.append(count_row("Index blood culture positive", coh.culture_pos.to_numpy(bool), cols))

    section("Treatment and outcomes")
    rows.append(count_row("Antibiotics started within 48 h", started, cols)[:2] + ["–", "–"])
    abx = coh.abx_h.to_numpy(float)
    rows.append(med_row("Time from time zero to the first antibiotic, h", np.where(started, abx, np.nan),
                        cols, 1)[:3] + ["–"])
    cls = r["cls"]
    known = started & (cls >= 0)
    rows.append(["Initial regimen class (starters)", "", "", ""])
    for c, nm in enumerate(CLASSES):
        k, cell = npct(cls == c, known)
        cell = f"<{MIN_CELL}" if small(k) else cell
        rows.append([f"  {nm}", cell, cell, "–"])
    dh = coh.death_h.to_numpy(float)
    rows.append(count_row("Death within 48 h", np.isfinite(dh) & (dh < 3 * K), cols))
    rows.append(count_row("Death within 30 days", r["y"] == 0, cols))

    head = ["Characteristic", f"All decision points (n = {n:,})", f"Antibiotics started within 48 h "
            f"(n = {int(started.sum()):,})", f"Not started within 48 h (n = {int((~started).sum()):,})"]
    vit_miss = max(int(missing[f].sum()) for f in ("hr", "mbp_min", "rr", "spo2_min"))
    vit_note = (f"Heart rate, mean arterial pressure, respiratory rate and oxygen saturation were missing in fewer "
                f"than {MIN_CELL} decision points each. " if vit_miss < MIN_CELL else "")
    L = ["# Supplementary Table 5", "",
         "Characteristics of the MIMIC-IV cohort. Generated by code/timing/make_supp_table_cohort.py.", "",
         "## Supplementary Table 5 | Characteristics of the MIMIC-IV cohort", "",
         "Characteristics of the 9,126 decision points (adult first ICU stays with an ICU blood culture; time zero, "
         "the first such culture), overall and by whether a systemic antibiotic was started within 48 h of time "
         "zero. Values are median (interquartile range) or n (%). Values at time zero are the last value recorded "
         "in the 24 h before time zero, the definition used for the analysis features; 'Not measured' counts "
         "decision points without any value in that window (these were carried at the cohort median in the "
         f"analysis). {vit_note}Initial regimen classes are percentages of starters whose regimen could be "
         "classified (Methods). Deaths within 30 days include deaths after discharge. Counts of 1–9 are shown as "
         f"<{MIN_CELL}; 'suppressed' marks the complementary cell.", ""]
    widths = (44, 22, 22, 22)
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "|".join("-" * w for w in widths) + "|")
    L += ["| " + " | ".join(rw) + " |" for rw in rows]
    text = re.sub(r"(?<![A-Za-z_])-(?=\d)", "−", "\n".join(L)) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(f"   wrote {OUT.name}: {len(rows)} rows; starters {int(started.sum()):,}, classified {int(known.sum()):,}")


if __name__ == "__main__":
    main()
