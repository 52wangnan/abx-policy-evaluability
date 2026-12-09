"""Semi-synthetic benchmark for antibiotic start-time regimes (v1).

Real part: the culture-anchored MIMIC-IV cohort (build_cohort.py), its
covariate trajectories over 3-hour steps (k = -8..15), real measurement masks.
Synthetic part, layered on the real trajectories:
  G       latent true bacterial infection; P(G=1) depends on real time-zero
          signs (temperature, WBC, lactate) and the real culture result
  Z_k     latent infection burden; grows when G=1 and untreated, is killed by
          antibiotics when G=1, drifts down when G=0
  Y_k     observed SOFA-like severity = real SOFA_k + 2 softplus(Z_k); it is
          affected by past treatment and drives future treatment (time-varying
          confounding) and death (truncation)
  A       antibiotic start step (absorbing); hazard depends on Y_k, its
          change, real lactate (when measured), vasopressor and culture result
  death   per-step hazard from Y_k, age, vasopressor; after the window,
          30-day survival depends on Y_K, age and, for G=0, exposure harm
          (C. difficile / toxicity), so earlier starts can hurt non-infected
          patients
Treatment depends only on the observed history (last MEASURED severity),
so sequential exchangeability holds given the recorded data.
Regimes g_s: start at step s if alive (s = 0..K-1), or never within the window (s = K).
Ground truth by Monte Carlo with common random numbers across regimes:
  population    P(alive at 30 d), E[sum_k Y_k alive_k], E[sum_k alive_k],
                while-alive burden ratio, per regime
  individual    the same, conditional on the unit's real covariates (G and
                noise integrated out), i.e. CATE-type truth over start time
Observed data: D factual draws per scenario (treatment, death, Y with an
informative measurement mask). Scenarios vary the confounding strength.
Everything is saved on the local disk; only aggregates are printed.
"""
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("MIMIC_WORK_DIR", Path.home() / "mimic")) / "derived" / "timing"
SIM = OUT / "semisynth"
K, PRE = 16, 8
FEATS = ["sofa24", "cardio", "resp", "renal", "cns", "coag", "liver", "hr", "mbp_min", "rr", "temp_max",
         "spo2_min", "lactate", "wbc", "creatinine", "platelet", "ne_dose", "invasive_vent"]
MASKED = ["lactate", "wbc", "creatinine", "platelet", "temp_max"]
SCENARIOS = {"conf_low": 0.5, "conf_mid": 1.0, "conf_high": 2.0}
DRAWS = 20
R_TRUTH = 64
P = dict(g0=-0.3, g_temp=0.6, g_wbc=0.5, g_lac=0.4, g_cul=2.5,
         z_g=0.5, z_r=0.3, z_sd=0.5, rho=0.9, grow=0.2, grow_ne=0.25, kill=0.5, drift=0.05, z_dr=0.1, z_eps=0.2,
         a0=None, a_dy=0.5, a_y=0.3, a_lac=0.5, a_ne=0.5, a_cul=0.8,
         h0=None, h_y=0.25, h_age=0.02, h_ne=0.5,
         s0=None, s_y=0.30, s_age=0.03, harm=0.03, s_c=1.2,
         m0=-1.0, m_y=0.25, m_tr=0.3)
P.update(grow_kink=0.0, k_kink=2, step_pen=0.0, k_step=8, lag_frac=1.0, k_lag=0,   # non-smooth mechanisms (off)
         kink_slope=0.0, harm_early=0.0, k_harm=4)
# Non-smooth truth curves for the go/no-go check (moderate confounding):
#   ns_kink  for infected patients each 3-h delay beyond 12 h adds irreversible harm: slope change at s = 4
#   ns_step  infected patients not started by 24 h develop an irreversible complication: jump at s = 8
#   ns_hump  starting before 12 h harms the non-infected (pre-culture broad spectrum), the earlier the more:
#            survival rises to a sharp peak at s = 4, then falls
NONSMOOTH = {"ns_kink": (1.0, dict(kink_slope=0.25, k_kink=4)),
             "ns_step": (1.0, dict(step_pen=1.5, k_step=8)),
             "ns_hump": (1.0, dict(harm_early=0.35, k_harm=4))}
TARGET = dict(treated_48h=0.55, death_48h=0.05, death_30d=0.22)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(0.0, x)


def load_real():
    coh = pd.read_parquet(OUT / "cohort.parquet").sort_values("stay_id").reset_index(drop=True)
    pan = pd.read_parquet(OUT / "panel.parquet").sort_values(["stay_id", "k"])
    n, T = len(coh), K + PRE
    arr = {}
    for f in FEATS + ["culture_pos_known", "alive", "in_icu"]:
        a = pan[f].to_numpy(dtype=float).reshape(n, T)
        arr[f] = a
    mask = {f: (~np.isnan(arr[f])).astype(np.int8) for f in MASKED}
    # forward fill within unit, then fill remaining with cohort median at time zero
    X = {}
    for f in FEATS:
        a = pd.DataFrame(arr[f]).ffill(axis=1).to_numpy()
        med = np.nanmedian(a[:, PRE - 1]) if np.isfinite(np.nanmedian(a[:, PRE - 1])) else 0.0
        a = np.where(np.isnan(a), med, a)
        X[f] = a
    X["ne_dose"] = np.minimum(X["ne_dose"], 1.0)
    return coh, X, mask, arr


def zscore(a, ref):
    return (a - np.mean(ref)) / (np.std(ref) + 1e-9)


class World:
    """Holds the real context and simulates the synthetic layers for any treatment rule."""

    def __init__(self, coh, X, p):
        self.n = len(coh)
        self.p = p
        t0 = PRE - 1                                         # last pre-t0 step = time zero information
        self.sofa = X["sofa24"][:, PRE:]                     # (n, K) real SOFA over the window
        self.r = zscore(self.sofa, X["sofa24"][:, t0])
        self.lac = X["lactate"][:, PRE:]
        self.ne = (X["ne_dose"][:, PRE:] > 0).astype(float)
        self.age = coh["age"].to_numpy(float)
        self.cul_known = np.zeros((self.n, K))
        pos_h = coh["culture_pos_h"].to_numpy(float)
        steps = np.arange(K) * 3.0
        self.cul_known = (np.nan_to_num(pos_h, nan=1e9)[:, None] <= steps[None, :]).astype(float)
        self.pG = sig(p["g0"] + p["g_temp"] * zscore(X["temp_max"][:, t0], X["temp_max"][:, t0])
                      + p["g_wbc"] * zscore(X["wbc"][:, t0], X["wbc"][:, t0])
                      + p["g_lac"] * zscore(X["lactate"][:, t0], X["lactate"][:, t0])
                      + p["g_cul"] * coh["culture_pos"].to_numpy(float))
        self.r0 = zscore(X["sofa24"][:, t0], X["sofa24"][:, t0])

    def run(self, rng_or_noise, start=None, gamma=1.0, rep=1):
        """Simulate rep replicates per unit. start: None = natural (hazard) assignment, int s = regime g_s.
        Returns dict of (n*rep,)-arrays; noise reused if a dict is passed (common random numbers)."""
        p, n = self.p, self.n
        if isinstance(rng_or_noise, dict):
            nz = rng_or_noise
        else:
            rng = rng_or_noise
            nz = dict(g=rng.random((rep, n)), z0=rng.standard_normal((rep, n)), ze=rng.standard_normal((rep, n, K)),
                      a=rng.random((rep, n, K)), d=rng.random((rep, n, K)), f=rng.random((rep, n)),
                      m=rng.random((rep, n, K)))
        rep = nz["g"].shape[0]
        G = (nz["g"] < self.pG[None, :]).astype(float)
        Z = p["z_g"] * G + p["z_r"] * self.r0[None, :] + p["z_sd"] * nz["z0"]
        alive = np.ones((rep, n), bool)
        treated = np.zeros((rep, n), bool)
        start_step = np.full((rep, n), K)
        death_step = np.full((rep, n), K + 1)              # K+1 = alive through window
        Y = np.zeros((rep, n, K))
        meas = np.zeros((rep, n, K), np.int8)
        burden = np.zeros((rep, n))
        alive_steps = np.zeros((rep, n))
        damage = np.zeros((rep, n))                         # irreversible: area under bacterial burden
        y_last = None                                       # last MEASURED severity (what the clinician sees)
        for k in range(K):
            y = self.sofa[None, :, k] + 2 * softplus(Z)
            Y[:, :, k] = y
            m_k = (nz["m"][:, :, k] < sig(p["m0"] + p["m_y"] * (y - 5) + p["m_tr"] * treated))
            if k == 0:
                m_k = np.ones_like(m_k)                     # severity is assessed when the culture is drawn
            meas[:, :, k] = m_k.astype(np.int8)
            y_prev = y if y_last is None else y_last
            y_last = np.where(m_k, y, y_prev)
            burden += np.where(alive, y, 0.0)
            alive_steps += alive
            damage += G * softplus(Z) * alive
            # treatment decision at step k (absorbing)
            if start is None:
                lam = sig(p["a0"] + gamma * (p["a_dy"] * (y_last - y_prev) + p["a_y"] * (y_last - 5)
                                             + p["a_lac"] * zscore(self.lac[None, :, k], self.lac[:, 0])
                                             + p["a_ne"] * self.ne[None, :, k]) + p["a_cul"] * self.cul_known[None, :, k])
                new = alive & ~treated & (nz["a"][:, :, k] < lam)
            else:
                new = alive & ~treated & (k == start)
            start_step = np.where(new, k, start_step)
            treated |= new
            # death within step k
            h = sig(p["h0"] + p["h_y"] * (y - 5) + p["h_age"] * (self.age[None, :] - 65) + p["h_ne"] * self.ne[None, :, k])
            die = alive & (nz["d"][:, :, k] < h)
            death_step = np.where(die, k, death_step)
            alive &= ~die
            # burden dynamics
            dr = self.r[:, min(k + 1, K - 1)] - self.r[:, k]
            grow = p["grow"] + p["grow_ne"] * self.ne[None, :, k] + p["grow_kink"] * (k >= p["k_kink"])
            grow = grow * (p["lag_frac"] if k < p["k_lag"] else 1.0)
            Z = (p["rho"] * Z + G * (grow - p["kill"] * treated) - (1 - G) * p["drift"]
                 + p["z_dr"] * dr[None, :] + p["z_eps"] * nz["ze"][:, :, k])
        y_end = self.sofa[None, :, K - 1] + 2 * softplus(Z)
        exposure = np.where(start_step < K, K - start_step, 0)
        s30 = sig(p["s0"] - p["s_y"] * (y_end - 5) - p["s_age"] * (self.age[None, :] - 65)
                  - p["harm"] * (1 - G) * exposure - p["s_c"] * damage / K
                  - p["step_pen"] * G * (start_step >= p["k_step"])
                  - p["kink_slope"] * G * np.maximum(0, start_step - p["k_kink"])
                  - p["harm_early"] * (1 - G) * np.maximum(0, p["k_harm"] - start_step))
        surv30 = alive & (nz["f"] < s30)
        return dict(G=G, start=start_step, death=death_step, surv30=surv30, burden=burden, alive_steps=alive_steps,
                    Y=Y, meas=meas), nz


def calibrate(world, gamma, seed=7):
    """Set a0, h0, s0 so that the factual world matches TARGET (bisection, common noise)."""
    p = world.p
    p["a0"] = p["a0"] if p["a0"] is not None else -3.0
    p["h0"] = p["h0"] if p["h0"] is not None else -6.0
    p["s0"] = p["s0"] if p["s0"] is not None else 2.0
    rng = np.random.default_rng(seed)
    _, nz = world.run(rng, start=K, gamma=gamma, rep=2)     # draw noise once

    def bisect(key, lo, hi, f, target):                      # f increasing in p[key]
        for _ in range(30):
            mid = (lo + hi) / 2
            p[key] = mid
            if f() < target:
                lo = mid
            else:
                hi = mid
        p[key] = (lo + hi) / 2

    for _ in range(3):                                       # a few passes: the three targets interact
        bisect("a0", -9, 2, lambda: (world.run(nz, None, gamma)[0]["start"] < K).mean(), TARGET["treated_48h"])
        bisect("h0", -12, 0, lambda: (world.run(nz, None, gamma)[0]["death"] <= K - 1).mean(), TARGET["death_48h"])
        # 30-day death decreases in s0: bisect on survival
        lo, hi = -3.0, 8.0
        for _ in range(30):
            p["s0"] = (lo + hi) / 2
            d30 = 1 - world.run(nz, None, gamma)[0]["surv30"].mean()
            lo, hi = (p["s0"], hi) if d30 > TARGET["death_30d"] else (lo, p["s0"])
        p["s0"] = (lo + hi) / 2


def truth(world, seed=11):
    rng = np.random.default_rng(seed)
    _, nz = world.run(rng, start=K, rep=R_TRUTH)
    out = {"surv30": [], "burden": [], "alive_steps": []}
    for s in range(K + 1):
        r, _ = world.run(nz, start=s)
        for key in out:
            out[key].append(r[key].mean(0))                 # individual truth: mean over replicates, (n,)
    return {k: np.stack(v, 1) for k, v in out.items()}      # (n, K+1)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=",".join(SCENARIOS), help=f"any of {list(SCENARIOS) + list(NONSMOOTH)}")
    args = ap.parse_args()
    todo = {}
    for name in args.scenarios.split(","):
        todo[name] = (SCENARIOS[name], {}) if name in SCENARIOS else NONSMOOTH[name]
    t_start = time.time()
    SIM.mkdir(parents=True, exist_ok=True)
    coh, X, mask, arr = load_real()
    n = len(coh)
    # real context saved once: baseline + window features, real masks
    if not (SIM / "context.npz").exists():
      np.savez_compressed(SIM / "context.npz", stay_id=coh["stay_id"].to_numpy(),
                        X=np.stack([X[f] for f in FEATS], -1).astype(np.float32),
                        M=np.stack([mask[f] for f in MASKED], -1), feats=np.array(FEATS), masked=np.array(MASKED),
                        age=coh["age"].to_numpy(np.float32), female=coh["female"].to_numpy(np.int8),
                        charlson=coh["charlson"].fillna(coh["charlson"].median()).to_numpy(np.float32),
                        culture_pos=coh["culture_pos"].to_numpy(np.int8),
                        culture_known=(np.nan_to_num(coh["culture_pos_h"].to_numpy(float), nan=1e9)[:, None]
                                       <= (np.arange(K) * 3.0)[None, :]).astype(np.int8))
    print(f"real context: n {n:,}, steps {K + PRE} (3 h), features {len(FEATS)}")
    print("scenario   | P(G=1)  treated48 death48 death30 | truth: P(alive 30d) s=0 / s=4 / s=8 / never | "
          "burden ratio s=0 / never | naive early-vs-late 30d survival diff vs truth")
    meta = json.loads((SIM / "meta.json").read_text())["params"] if (SIM / "meta.json").exists() else {}
    for name, (gamma, extra) in todo.items():
        w = World(coh, X, {**P, **extra})
        calibrate(w, gamma)
        tr = truth(w)
        pop = {k: v.mean(0) for k, v in tr.items()}
        ratio = pop["burden"] / pop["alive_steps"]
        draws = {k: [] for k in ("start", "death", "surv30", "Y", "meas", "G")}
        for d in range(DRAWS):
            r, _ = w.run(np.random.default_rng(1000 + d), start=None, gamma=gamma, rep=1)
            for k in draws:
                draws[k].append(r[k][0])
        draws = {k: np.stack(v) for k, v in draws.items()}
        np.savez_compressed(SIM / f"{name}.npz", **{k: v for k, v in draws.items()},
                            truth_surv30=tr["surv30"].astype(np.float32), truth_burden=tr["burden"].astype(np.float32),
                            truth_alive_steps=tr["alive_steps"].astype(np.float32), gamma=gamma)
        meta[name] = {k: (float(v) if v is not None else None) for k, v in w.p.items()}
        # aggregate diagnostics on draw 0
        st, dt, sv = draws["start"][0], draws["death"][0], draws["surv30"][0]
        early, late = st <= 1, st >= 8                       # started within 6 h vs after 24 h or never
        naive = sv[early].mean() - sv[late].mean()
        true_c = pop["surv30"][:2].mean() - pop["surv30"][8:].mean()
        print(f"{name:10s} | {w.pG.mean():.2f}   {(st < K).mean():.2f}      {(dt <= K - 1).mean():.3f}   "
              f"{1 - sv.mean():.3f}  | {pop['surv30'][0]:.3f} / {pop['surv30'][4]:.3f} / {pop['surv30'][8]:.3f} / "
              f"{pop['surv30'][K]:.3f} | {ratio[0]:.2f} / {ratio[K]:.2f} | naive {naive:+.3f} vs truth {true_c:+.3f}")
        idx = [0, 1, 2, 3, 4, 6, 7, 8, 9, 12, 15, K]
        print(f"{'':10s}   truth P(alive 30d) at start step " + ", ".join(f"{i if i < K else 'never'}: {pop['surv30'][i]:.3f}" for i in idx))
        shock = X["ne_dose"][:, PRE] > 0
        for lab, msk in (("shock at t0", shock), ("no shock", ~shock), ("P(G) top third", w.pG >= np.quantile(w.pG, 2 / 3)),
                         ("P(G) bottom third", w.pG <= np.quantile(w.pG, 1 / 3))):
            c = tr["surv30"][msk].mean(0)
            print(f"{'':10s}   {lab:18s} n {msk.sum():5,}: s=0 {c[0]:.3f}, s=4 {c[4]:.3f}, s=8 {c[8]:.3f}, never {c[K]:.3f}")
        # heterogeneity of individual truth: share of units whose best start is 'now' vs 'never'
        best = tr["surv30"].argmax(1)
        print(f"{'':10s}   individual best start: step 0 {np.mean(best == 0):.1%}, never {np.mean(best == K):.1%}, "
              f"other {np.mean((best > 0) & (best < K)):.1%}; SD of individual (s=0 minus never) "
              f"{np.std(tr['surv30'][:, 0] - tr['surv30'][:, K]):.3f}")
    (SIM / "meta.json").write_text(json.dumps({"params": meta, "K": K, "PRE": PRE, "draws": DRAWS,
                                               "r_truth": R_TRUTH, "target": TARGET}, indent=1))
    print(f"({time.time() - t_start:.0f}s) saved to {SIM}")


if __name__ == "__main__":
    main()
