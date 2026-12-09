"""MIMIC-IV analysis of the joint start-time x class regimes (plan sections 4, 5, 7).

--diag      positivity diagnostics only (no outcome is used): start-hazard and class-propensity distributions,
            cumulative follow probabilities, IPW effective sample sizes and truncation shares per regime
--analyze   the pre-specified outcome analysis (run only after the diagnostics are reviewed)
Aggregate output only; counts below 10 suppressed. Individual-level arrays stay in memory.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mimic"))
from safe import LOCAL_DIR, connect, sanitize, suppress  # noqa: E402

import multiclass as mc                                          # noqa: E402
from estimators import K, PRE, REAL_WINDOW, hazard_model, sig   # noqa: E402

D = LOCAL_DIR / "derived" / "timing"
CODE = {"A": 0, "B": 1, "C1": 2, "C2": 2, "D_bl": 3, "D_fq": 3, "E": 4}


def build_real(regimen_h=3.0, carb_as_deviation=False, c1_only=False, outcome_days=30):
    import data_checks_multiclass as dcm
    from data_checks_multiclass import GROUP, pull, regimens
    dcm.REGIMEN_H = regimen_h
    con = connect(read_only=True)
    try:
        coh, rx, mi = pull(con)
    except Exception as err:                                      # noqa: BLE001
        print("ERROR " + sanitize(err))
        raise SystemExit(1)
    dp, _ = regimens(coh, rx)
    coh = coh.sort_values("stay_id").reset_index(drop=True)
    dp = dp.set_index("stay_id").loc[coh.stay_id]
    n = len(coh)
    pan = pd.read_parquet(D / "panel.parquet").sort_values(["stay_id", "k"])
    feats = REAL_WINDOW + ["cns", "m_lactate", "culture_pos_known"]
    T = K + PRE
    arr = {}
    for f in feats:
        a = pan[f].to_numpy(float).reshape(n, T)
        if f not in ("m_lactate", "culture_pos_known"):
            a = pd.DataFrame(a).ffill(axis=1).to_numpy()
            a = np.where(np.isnan(a), np.nanmedian(a[:, PRE - 1]), a)
        arr[f] = np.nan_to_num(a)
    base = [coh.age, coh.female, coh.charlson.fillna(coh.charlson.median()), arr["sofa24"][:, PRE - 1],
            arr["sofa24"][:, :PRE].max(1), arr["ne_dose"][:, PRE - 1] > 0, arr["invasive_vent"][:, PRE - 1],
            np.log1p(coh.icu_to_t0_h.clip(lower=0)),
            coh.admission_type.astype(str).str.contains("EMER|URGENT", case=False)]
    for u in ("MICU", "SICU", "CVICU", "TSICU", "CCU"):
        base.append(coh.first_careunit.astype(str).str.contains(u, case=False))
    cols = [np.repeat(np.asarray(b, float)[:, None], K, 1) for b in base]
    for f in REAL_WINDOW + ["cns"]:
        a = arr[f][:, PRE:]
        cols.append((a > 0).astype(float) if f == "ne_dose" else a)
    sofa = arr["sofa24"]
    cols += [sofa[:, PRE:] - sofa[:, PRE - 1:-1], arr["m_lactate"][:, PRE:], arr["culture_pos_known"][:, PRE:],
             np.repeat((np.arange(K) / K)[None, :], n, 0)]
    F = np.stack(cols, -1)
    F = (F - F.reshape(-1, F.shape[-1]).mean(0)) / (F.reshape(-1, F.shape[-1]).std(0) + 1e-9)
    F = np.concatenate([np.ones((n, K, 1)), F], -1)
    abx = dp.abx_h.to_numpy(float)
    start = np.where(np.isfinite(abx) & (abx < 3 * K), np.floor(abx / 3), K).astype(int)
    cls = np.array([CODE.get(c, -1) if isinstance(c, str) else -1 for c in dp.cls])
    sets = dp["set"].to_numpy()
    if carb_as_deviation:                                         # sensitivity: carbapenem starts deviate from A-D
        carb = np.array([isinstance(v, frozenset) and bool(v & GROUP["carb"]) for v in sets])
        cls = np.where(carb, 4, cls)
    if c1_only:                                                   # sensitivity: class C = anti-MRSA monotherapy only
        cls = np.where(np.asarray(dp.cls) == "C2", 4, cls)
    cls = np.where(start < K, cls, -1)
    dh = coh.death_h.to_numpy(float)
    death = np.where(np.isfinite(dh) & (dh < 3 * K), np.floor(np.maximum(dh, 0) / 3), K + 1).astype(int)
    y = (~(np.isfinite(dh) & (dh <= 24 * outcome_days))).astype(float)
    return dict(F=F, start=start, cls=cls, death=death, y=y, shock0=arr["ne_dose"][:, PRE - 1] > 0,
                vent0=arr["invasive_vent"][:, PRE - 1] > 0)


def q(x, qs=(0.01, 0.05, 0.5, 0.95, 0.99)):
    return " ".join(f"p{int(v * 100)}={np.quantile(x, v):.4f}" for v in qs)


def diag(d):
    F, start, cls, death = d["F"], d["start"], d["cls"], d["death"]
    n = len(start)
    print(f"== positivity diagnostics (no outcomes used); decision points {n:,}; started within 48 h "
          f"{suppress(int((start < K).sum()))}; class E or unclassified among starters {suppress(int(((cls == 4) | (cls < 0))[start < K].sum()))}")
    idx = np.arange(n)
    beta = hazard_model(F, start, death, idx)
    h = sig(F @ beta)
    cumu = np.cumprod(1 - h, 1)
    for k in (0, 1, 4, 8, 15):
        ar = (start >= k) & (death >= k)
        print(f"   start hazard at step {k:2d} (at risk {ar.sum():,}): {q(h[ar, k])}")
    last = np.minimum(death, K - 1)
    c = cumu[idx, last]
    print(f"   P(no start through 48 h or death | H), all units: {q(c)}; share < 1e-3 {np.mean(c < 1e-3) * 100:.1f}%, "
          f"< 1e-2 {np.mean(c < 1e-2) * 100:.1f}%")
    w = (start == K) / np.clip(c, 1e-3, None)
    print(f"   never regime: mean IPW weight (should be ~1) {w.mean():.3f}; ESS {w.sum() ** 2 / (w ** 2).sum():.0f}")
    cm = mc.class_model(F, start, cls, death, idx)
    pi = mc.class_prob(cm, F)
    print("   regime (window|class): mean IPW weight (~1 if supported) | ESS | share of followers truncated")
    for w_name, ss in mc.WINDOWS.items():
        for a in range(mc.NA):
            Wt, trunc, hits = np.zeros(n), 0, 0
            for s in ss:
                prev = cumu[:, s - 1] if s > 0 else 1.0
                den = prev * h[:, s] * np.clip(pi[:, s, a], mc.PI_MIN, None)
                hit = (start == s) & (cls == a)
                died = (start > death) & (death < s)
                Wt += (hit / np.clip(den, mc.DEN_MIN, None) + died / np.clip(cumu[idx, last], mc.DEN_MIN, None)) / len(ss)
                trunc += int((hit & (den < mc.DEN_MIN)).sum())
                hits += int(hit.sum())
            print(f"   {w_name:7s}|{mc.CLS[a]}  {Wt.mean():6.3f} | {Wt.sum() ** 2 / (Wt ** 2).sum():6.0f} | "
                  f"{100 * trunc / max(hits, 1):5.1f}% of {suppress(hits)}")
    for lab, m in (("shock at t0", d["shock0"]), ("no shock", ~d["shock0"])):
        print(f"   {lab:12s} n {m.sum():,}: P(no start through 48 h) median {np.median(c[m]):.3f}, share < 0.01 "
              f"{np.mean(c[m] < 0.01) * 100:.1f}%; P(start at step 0) median {np.median(h[m, 0]):.3f}")


def best_set(Phi, Lm, names, seed=0):
    """Regimes not shown worse than the empirical best (one-sided simultaneous, multiplier bootstrap)."""
    est, _, infl = mc.linear(Lm, Phi)
    b = int(np.argmax(est))
    D = infl - infl[b][None, :]
    keep = [i for i in range(len(est)) if i != b]
    se = D[keep].std(1, ddof=1) / np.sqrt(Phi.shape[1])
    n = Phi.shape[1]
    rng = np.random.default_rng(seed)
    mx = []
    for _ in range(8):
        g = rng.standard_normal((n, 500))
        mx.append(((D[keep] @ g) / n / se[:, None]).max(0))
    c = float(np.quantile(np.concatenate(mx), 0.95))
    diff = est[keep] - est[b]
    return [names[b]] + [names[i] for i, dd, s_ in zip(keep, diff, se) if dd + c * s_ >= 0]


def report(d, res, title, full=True):
    Phi, n = res["Phi"], len(d["y"])
    print(f"\n== {title}")
    Wm, names = mc.window_matrix(mc.WINDOWS)
    est, se, infl = mc.linear(Wm, Phi)
    c = mc.supt_crit(infl)
    print(f"   survival under window x class regimes (%, 95% CI; simultaneous band uses sup-t {c:.2f})")
    for i, nm in enumerate(names):
        print(f"   {nm:10s} {100 * est[i]:5.1f} ({100 * (est[i] - 1.96 * se[i]):5.1f}, {100 * (est[i] + 1.96 * se[i]):5.1f})  "
              f"simult. ({100 * (est[i] - c * se[i]):5.1f}, {100 * (est[i] + c * se[i]):5.1f})   plug-in {100 * (Wm[i] @ res['plug']):5.1f}")
    if not full:
        return
    Cm, cn = mc.contrast_matrix(mc.WINDOWS)
    ce, cse, cinf = mc.linear(Cm, Phi)
    cc = mc.supt_crit(cinf)
    print(f"   contrasts (percentage points, 95% CI; simultaneous sup-t {cc:.2f})")
    for i, nm in enumerate(cn):
        print(f"   {nm:36s} {100 * ce[i]:+5.1f} ({100 * (ce[i] - 1.96 * cse[i]):+5.1f}, {100 * (ce[i] + 1.96 * cse[i]):+5.1f})  "
              f"simult. ({100 * (ce[i] - cc * cse[i]):+5.1f}, {100 * (ce[i] + cc * cse[i]):+5.1f})")
    stat, df, pv = mc.additivity_wald(Phi)
    print(f"   P3 additivity of window x class: Wald {stat:.2f} on {df} df, p = {pv:.3f}")
    print(f"   P4 best-regime confidence set: {', '.join(best_set(Phi, Wm, names))}")
    ne, nse, _ = mc.linear(np.eye(mc.NA), res["PhiN"])
    print("   S1 natural timing, class switch d_a: " + "; ".join(
        f"{mc.CLS[a]} {100 * ne[a]:.1f} ({100 * (ne[a] - 1.96 * nse[a]):.1f}, {100 * (ne[a] + 1.96 * nse[a]):.1f})" for a in range(mc.NA)))
    L = np.array([[1, -1, 0, 0], [1, 0, -1, 0], [0, 1, 0, -1]], float)
    de, dse, _ = mc.linear(L, res["PhiN"])
    for lab, e_, s_ in zip(("A-B", "A-C", "B-D"), de, dse):
        print(f"      d_{lab}: {100 * e_:+.1f} ({100 * (e_ - 1.96 * s_):+.1f}, {100 * (e_ + 1.96 * s_):+.1f})")
    W5, n5 = mc.window_matrix(mc.WINDOWS5)
    e5, s5, _ = mc.linear(W5, Phi)
    print("   secondary 5 windows: " + "; ".join(f"{nm} {100 * e:.1f} (+/-{196 * s:.1f})" for nm, e, s in zip(n5, e5, s5)))
    Pm = mc.projection_matrix()
    pe, pse, _ = mc.linear(Pm, Phi)
    print("   S3 projection (cubic in s + class + class x linear s): " + "; ".join(
        f"{mc.CLS[a]} s0 {100 * pe[a]:.1f} s4 {100 * pe[4 * mc.NA + a]:.1f} s8 {100 * pe[8 * mc.NA + a]:.1f} s15 {100 * pe[15 * mc.NA + a]:.1f}"
        for a in range(mc.NA)))
    for lab, m in (("shock at t0", d["shock0"]), ("no shock at t0", ~d["shock0"]), ("ventilated at t0", d["vent0"]),
                   ("not ventilated", ~d["vent0"])):
        es, ss, _ = mc.linear(Cm, Phi[:, m])
        sel = [i for i, nm in enumerate(cn) if nm.startswith("P2") or nm.startswith("P1 ") and ":" in nm]
        print(f"   subgroup {lab} (n {m.sum():,}): " + "; ".join(f"{cn[i]} {100 * es[i]:+.1f} (+/-{196 * ss[i]:.1f})" for i in sel))
    print(f"   ESS per regime: min {res['ess'].min():.0f}, median {np.median(res['ess']):.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--learner", default="logit")
    ap.add_argument("--sens", action="store_true", help="also run the pre-specified sensitivity analyses")
    args = ap.parse_args()
    d = build_real()
    if args.diag:
        diag(d)
    if args.analyze:
        res = mc.estimate(d, kind=args.learner, seed=0)
        report(d, res, f"MAIN ANALYSIS (learner {args.learner}, pi >= {mc.PI_MIN}, denominators >= {mc.DEN_MIN})")
        if args.sens:
            other = "hgb" if args.learner == "logit" else "logit"
            report(d, mc.estimate(d, kind=args.learner, seed=0, pi_min=0.05, den_min=1e-2),
                   "S-1 truncation pi >= 0.05, denominators >= 1e-2", full=False)
            report(build_real(regimen_h=6.0), mc.estimate(build_real(regimen_h=6.0), kind=args.learner, seed=0),
                   "S-2 initial regimen = orders within 6 h", full=False)
            dd = build_real(carb_as_deviation=True)
            report(dd, mc.estimate(dd, kind=args.learner, seed=0), "S-3 carbapenem starts treated as deviations", full=False)
            dd = build_real(c1_only=True)
            report(dd, mc.estimate(dd, kind=args.learner, seed=0), "S-4 class C = anti-MRSA monotherapy (C1) only", full=False)
            report(d, mc.estimate(d, kind=other, seed=0), f"S-5 learner {other}", full=False)
            dd = build_real(outcome_days=90)
            report(dd, mc.estimate(dd, kind=args.learner, seed=0), "S-7 90-day survival", full=False)
            print("   S-6 (eMAR start times) not run in v1")


if __name__ == "__main__":
    main()
