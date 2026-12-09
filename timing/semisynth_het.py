"""Heterogeneous scenario for learning class-recommendation policies at the natural start time (plan section 10).

Built on semisynth_multiclass.WorldMC (real MIMIC-IV trajectories, synthetic infection layers). Changes:
  pathogen type O | G=1 now depends nonlinearly on the real pre-t0 trajectory (24 h, 8 steps):
      MRSA-like (M):   fever (>= 2 steps > 38.0) AND leukocytosis (max WBC > 12); sustained ventilation (>= 6 steps)
      resistant GN (R): rising lactate (> 0.5 mmol/L over the window) AND hypotension (min MBP < 65); creatinine > 2
  escalation to A after the start is rarer (e0 = -4.0), so the initial class matters more
  anti-MRSA toxicity is multiplied for patients whose creatinine rose in the pre-t0 window
so the best class differs between patients and depends on temporal patterns in the history.
For every draw the generator also stores P[i, a]: expected 30-day survival (given the simulated path) of unit i when it starts at its natural time (same
pre-start path, common random numbers) with class a, averaged over R_PO replicates of the latent pathogen type
and of all post-start noise. The value of any class-recommendation policy d at the natural start time is then
mean_i P[i, d_i]. Aggregate output only; arrays stay in ~/mimic.
"""
import argparse
import json
import time

import numpy as np

from semisynth_multiclass import NA, NC, PM, WorldMC, calibrate
from semisynth_timing import PRE, SIM, K, P, load_real

HET = dict(m0=-1.4, m_fw=4.0, m_vent=1.6, m_ch=0.2, r0=-1.4, r_lh=4.0, r_cr=1.6, r_ch=0.2, tox_cr=6.0)
P_HET = {**P, "harm": 0.05, "grow": 0.35, "kill": 0.7, "s_c": 2.0}   # mc_*: harm 0.03, grow 0.2, kill 0.5, s_c 1.2
PM_HET = {**PM, "e0": -4.0}                                     # less rescue by escalation than in mc_*
SCEN = {"het_mid": (0.35, 0.5), "het_high": (0.7, 1.0), "lin_high": (0.7, 1.0)}   # lin_*: smooth control
LIN = dict(m0=-1.4, m_t=1.2, m_w=1.2, m_v=1.0, r0=-1.4, r_l=1.2, r_p=1.2, r_c=1.0, ch=0.2, tox=6.0)
DRAWS, R_PO = 20, 16


def pre_signals(X):
    pre = slice(0, PRE)
    temp, wbc, vent = X["temp_max"][:, pre], X["wbc"][:, pre], X["invasive_vent"][:, pre]
    lac, mbp, cr = X["lactate"][:, pre], X["mbp_min"][:, pre], X["creatinine"][:, pre]
    return dict(fever_wbc=((temp > 38.0).sum(1) >= 2) & (wbc.max(1) > 12),
                vent_sus=(vent > 0).sum(1) >= 6,
                lac_hypo=((lac[:, -1] - lac[:, 0]) > 0.5) & (mbp.min(1) < 65),
                cr_high=cr.max(1) > 2.0,
                cr_rise=(cr[:, -1] - cr[:, 0]) > 0.3)


def lin_signals(X):
    pre = slice(0, PRE)
    z = lambda a: np.clip((a - a.mean()) / (a.std() + 1e-9), -3, 3)          # noqa: E731
    temp, wbc, vent = X["temp_max"][:, pre], X["wbc"][:, pre], X["invasive_vent"][:, pre]
    lac, mbp, cr = X["lactate"][:, pre], X["mbp_min"][:, pre], X["creatinine"][:, pre]
    return dict(temp_mean=z(temp.mean(1)), wbc_max=z(wbc.max(1)), vent_frac=z((vent > 0).mean(1)),
                lac_slope=z(lac[:, -1] - lac[:, 0]), mbp_min=z(mbp.min(1)), cr_max=z(cr.max(1)),
                cr_slope=z(cr[:, -1] - cr[:, 0]))


class WorldHet(WorldMC):
    def __init__(self, coh, X, p, pm, het, form="het"):
        super().__init__(coh, X, p, pm)
        if form == "lin":                                       # smooth, linear in summary features (control)
            sg, c = lin_signals(X), LIN
            self.sig = {k: v > 1 for k, v in sg.items()}       # shares of z > 1, for the description only
            lm = c["m0"] + c["m_t"] * sg["temp_mean"] + c["m_w"] * sg["wbc_max"] + c["m_v"] * sg["vent_frac"] + c["ch"] * self.chz
            lr = c["r0"] + c["r_l"] * sg["lac_slope"] - c["r_p"] * sg["mbp_min"] + c["r_c"] * sg["cr_max"] + c["ch"] * self.chz
            e = np.exp(np.stack([lm, lr, np.zeros_like(lm)], 1))
            self.pO = e / e.sum(1, keepdims=True)
            self.tox = 1.0 + c["tox"] / (1 + np.exp(-(1.5 * sg["cr_slope"] - 1.5)))
            return
        sg = self.sig = pre_signals(X)
        lm = het["m0"] + het["m_fw"] * sg["fever_wbc"] + het["m_vent"] * sg["vent_sus"] + het["m_ch"] * self.chz
        lr = het["r0"] + het["r_lh"] * sg["lac_hypo"] + het["r_cr"] * sg["cr_high"] + het["r_ch"] * self.chz
        e = np.exp(np.stack([lm, lr, np.zeros_like(lm)], 1))
        self.pO = e / e.sum(1, keepdims=True)
        self.tox = 1.0 + het["tox_cr"] * sg["cr_rise"]


def potential(w, nz, gamma, gamma_c, seed):
    """P[i, a] for a in A-D and the clinician's own class, natural start; nz has rep = 1."""
    nat, _ = w.run(nz, gamma=gamma, gamma_c=gamma_c)
    S = nat["start"][0]
    rng = np.random.default_rng(seed)
    nzR = {k: np.repeat(v, R_PO, 0) for k, v in nz.items()}
    steps = np.arange(K)[None, None, :]
    post, after = steps >= S[None, :, None], steps > S[None, :, None]
    for key, mask in (("ze", post), ("d", post), ("e", post), ("m", after)):    # m at S is seen before the start
        fresh = rng.standard_normal(nzR[key].shape) if key == "ze" else rng.random(nzR[key].shape)
        nzR[key] = np.where(mask, fresh, nzR[key])
    nzR["f"], nzR["o"] = rng.random(nzR["f"].shape), rng.random(nzR["o"].shape)
    Pm = np.zeros((w.n, NA + 1), np.float32)
    for a in range(NA + 1):
        r, _ = w.run(nzR, start=None, cls=None if a == NA else a, gamma=gamma, gamma_c=gamma_c)
        assert (r["start"] == S[None, :]).all(), "start times must not depend on the class"
        Pm[:, a] = r["p30"].mean(0)
    return nat, Pm


def describe(name, w, nat, Pm):
    st, c = nat["start"][0], nat["cls"][0]
    starter = st < K
    best = Pm[:, :NA].argmax(1)
    v_nat, v_cls = Pm[:, NA].mean(), Pm[:, :NA].mean(0)
    v_or = Pm[np.arange(w.n), best].mean()
    sg = w.sig
    print(f"== {name}: P(G) {w.pG.mean():.2f}; P(O=M,R,S | G=1) {np.round((w.pO * w.pG[:, None]).sum(0) / w.pG.sum(), 2)}; "
          f"treated48 {starter.mean():.2f}; death30 {1 - nat['surv30'][0].mean():.3f}")
    print("   pre-t0 signals (share): " + "; ".join(f"{k} {v.mean():.3f}" for k, v in sg.items()))
    print(f"   P(O=M | G=1) q05/50/95 {np.round(np.quantile(w.pO[:, 0], [.05, .5, .95]), 2)}; "
          f"P(O=R | G=1) {np.round(np.quantile(w.pO[:, 1], [.05, .5, .95]), 2)}")
    print("   class shares among starters " + " ".join(f"{'ABCDE'[j]} {(c[starter] == j).mean():.3f}" for j in range(NC)))
    print(f"   policy values (30-day survival): clinician {v_nat:.4f}; single class " +
          " ".join(f"{'ABCD'[a]} {v_cls[a]:.4f}" for a in range(NA)) + f"; oracle-on-latent-G {v_or:.4f}")
    print(f"   oracle - best single {100 * (v_or - v_cls.max()):+.2f} pp; oracle - clinician {100 * (v_or - v_nat):+.2f} pp; "
          f"best single - clinician {100 * (v_cls.max() - v_nat):+.2f} pp")
    print("   oracle class among starters " + " ".join(f"{'ABCD'[a]} {(best[starter] == a).mean():.2f}" for a in range(NA)))
    gap = Pm[starter, :NA].max(1) - np.sort(Pm[starter, :NA], 1)[:, -2]
    print(f"   per-starter gap best - second best (pp) q50/75/90 {np.round(100 * np.quantile(gap, [.5, .75, .9]), 2)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=",".join(SCEN))
    ap.add_argument("--diag", action="store_true", help="one draw, describe heterogeneity, save nothing")
    args = ap.parse_args()
    t0 = time.time()
    coh, X, _, _ = load_real()
    meta = {}
    for name in args.scenarios.split(","):
        gamma, gamma_c = SCEN[name]
        w = WorldHet(coh, X, dict(P_HET), PM_HET, HET, form=name.split("_")[0])
        calibrate(w, gamma, gamma_c)
        if args.diag:
            nz = w.run(np.random.default_rng(1000), start=K, rep=1)[1]
            nat, Pm = potential(w, nz, gamma, gamma_c, seed=5000)
            describe(name, w, nat, Pm)
            print(f"   ({time.time() - t0:.0f}s)", flush=True)
            continue
        draws = {k: [] for k in ("start", "cls", "death", "surv30", "Y", "meas", "G", "O", "P")}
        for d in range(DRAWS):
            nz = w.run(np.random.default_rng(1000 + d), start=K, rep=1)[1]
            nat, Pm = potential(w, nz, gamma, gamma_c, seed=5000 + d)
            for k in draws:
                draws[k].append(Pm if k == "P" else nat[k][0])
            if d == 0:
                describe(name, w, nat, Pm)
        draws = {k: np.stack(v) for k, v in draws.items()}
        np.savez_compressed(SIM / f"{name}.npz", **draws, pO=w.pO.astype(np.float32), gamma=gamma)
        meta[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in {**w.p, **w.pm, **HET}.items()}
        print(f"   saved {DRAWS} draws ({time.time() - t0:.0f}s)", flush=True)
    if meta:
        old = json.loads((SIM / "meta_het.json").read_text()) if (SIM / "meta_het.json").exists() else {}
        (SIM / "meta_het.json").write_text(json.dumps({**old, **meta}, indent=1))


if __name__ == "__main__":
    main()
