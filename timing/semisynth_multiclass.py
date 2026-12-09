"""Multi-class semi-synthetic benchmark: antibiotic start time x initial regimen class (A-D, plus E).

Built on semisynth_timing.World (real MIMIC-IV covariate trajectories, synthetic infection layers). Added:
  O        pathogen type of infected patients: MRSA-like (M), resistant gram-negative (R), susceptible (S);
           P(O | G=1) depends on real Charlson and ventilation at t0 (both in the analysis history)
  class    natural initial class at the start step: multinomial in last measured severity, vasopressor and
           ventilation at the step, and Charlson; intercepts calibrated to the real shares (35/16/22/22/5 %)
  coverage kill rate = kill x cover[class, O]; inadequate coverage lets the burden grow
  escalate after the start, non-A classes escalate to A with a hazard rising in measured severity (natural
           course in every regime, as in usual care)
  harm     exposure harm for non-infected patients scales with breadth (A > C > B > E > D); anti-MRSA exposure
           adds a toxicity term for everyone
Regimes with ground truth (common random numbers): g_{s,a} for s = 0..15, a in A-D (index s*4+a), never
(index 64), and natural-timing class switches d_a (index 65+a). Aggregate output only.
"""
import argparse
import json
import time

import numpy as np

from semisynth_timing import PRE, SIM, TARGET, K, P, World, load_real, sig, softplus, zscore

NA, NC = 4, 5
CLASS_SHARE = np.array([0.353, 0.155, 0.219, 0.222, 0.050])
COVER = np.array([[1.0, 1.0, 1.0],          # A: anti-MRSA + broad GN          columns: M, R, S
                  [0.1, 1.0, 1.0],          # B: broad GN
                  [1.0, 0.1, 0.5],          # C: anti-MRSA (+/- narrow backbone)
                  [0.1, 0.2, 1.0],          # D: narrow beta-lactam / FQ
                  [0.1, 0.1, 0.4]])         # E: other
PM = dict(o_m0=-1.2, o_m_ch=0.4, o_m_vent=0.3, o_r0=-0.9, o_r_vent=0.6, o_r_ch=0.3,
          c_y=[0.30, 0.15, 0.0, -0.20, -0.10], c_ne=[0.5, 0.3, 0.0, -0.3, -0.2],
          c_vent=[0.3, 0.4, 0.0, -0.3, 0.0], c_ch=[0.3, 0.0, 0.3, 0.0, 0.0],
          e0=-3.2, e_y=0.30, hcls=[1.5, 1.1, 1.2, 0.6, 0.8], harm_v=0.012)
SCEN = {"mc_mid": (0.35, 0.5), "mc_high": (0.7, 1.0)}   # (start-hazard confounding, class-choice confounding),
# calibrated so that the fitted start hazards resemble MIMIC-IV (step-0 p99 about 0.37 in the real data, mc_real_diag.log)
DRAWS, R_TRUTH = 20, 32
N_REG = K * NA + 1 + NA


class WorldMC(World):
    def __init__(self, coh, X, p, pm):
        super().__init__(coh, X, p)
        self.pm = {**pm, "c0": np.log(CLASS_SHARE)}
        self.vent = X["invasive_vent"][:, PRE:]
        vent0 = X["invasive_vent"][:, PRE - 1]
        ch = coh["charlson"].fillna(coh["charlson"].median()).to_numpy(float)
        self.chz = zscore(ch, ch)
        lm = pm["o_m0"] + pm["o_m_ch"] * self.chz + pm["o_m_vent"] * vent0
        lr = pm["o_r0"] + pm["o_r_vent"] * vent0 + pm["o_r_ch"] * self.chz
        e = np.exp(np.stack([lm, lr, np.zeros_like(lm)], 1))
        self.pO = e / e.sum(1, keepdims=True)                     # (n, 3): M, R, S
        self.tox = np.ones(self.n)                                # anti-MRSA toxicity multiplier (1 = homogeneous)

    def class_probs(self, y_last, k, gamma):
        pm = self.pm
        L = (pm["c0"][None, None, :]
             + gamma * (np.array(pm["c_y"])[None, None, :] * (y_last[..., None] - 5)
                        + np.array(pm["c_ne"])[None, None, :] * self.ne[None, :, k, None]
                        + np.array(pm["c_vent"])[None, None, :] * self.vent[None, :, k, None]
                        + np.array(pm["c_ch"])[None, None, :] * self.chz[None, :, None]))
        L -= L.max(-1, keepdims=True)
        E = np.exp(L)
        return E / E.sum(-1, keepdims=True)

    def run(self, rng_or_noise, start=None, cls=None, gamma=1.0, rep=1, gamma_c=None, policy=None):
        """start: None natural hazard, int s forced at s (K = never). cls: None natural class, int a forced.
        policy: optional callable policy(k, state) -> (start or None, class or None), arrays (rep, n); None keeps the
        natural start decision / class drawn with the same noise. Overrides start and cls (sim_policy.py)."""
        p, pm, n = self.p, self.pm, self.n
        gc = gamma if gamma_c is None else gamma_c
        if isinstance(rng_or_noise, dict):
            nz = rng_or_noise
        else:
            rng = rng_or_noise
            nz = dict(g=rng.random((rep, n)), z0=rng.standard_normal((rep, n)), ze=rng.standard_normal((rep, n, K)),
                      a=rng.random((rep, n, K)), d=rng.random((rep, n, K)), f=rng.random((rep, n)),
                      m=rng.random((rep, n, K)), o=rng.random((rep, n)), c=rng.random((rep, n)),
                      e=rng.random((rep, n, K)))
        rep = nz["g"].shape[0]
        G = (nz["g"] < self.pG[None, :]).astype(float)
        cO = np.cumsum(self.pO, 1)
        O = (nz["o"][..., None] > cO[None, :, :2]).sum(-1)           # 0 M, 1 R, 2 S
        Z = p["z_g"] * G + p["z_r"] * self.r0[None, :] + p["z_sd"] * nz["z0"]
        alive = np.ones((rep, n), bool)
        treated = np.zeros((rep, n), bool)
        start_step = np.full((rep, n), K)
        cls0 = np.full((rep, n), -1)
        cur = np.full((rep, n), -1)
        death_step = np.full((rep, n), K + 1)
        Y = np.zeros((rep, n, K))
        meas = np.zeros((rep, n, K), np.int8)
        damage = np.zeros((rep, n))
        harm_acc = np.zeros((rep, n))
        mrsa_acc = np.zeros((rep, n))
        hcls = np.array(pm["hcls"])
        rr = np.arange(rep)[:, None]
        nn = np.arange(n)[None, :]
        y_last = None
        for k in range(K):
            y = self.sofa[None, :, k] + 2 * softplus(Z)
            Y[:, :, k] = y
            m_k = nz["m"][:, :, k] < sig(p["m0"] + p["m_y"] * (y - 5) + p["m_tr"] * treated)
            if k == 0:
                m_k = np.ones_like(m_k)
            meas[:, :, k] = m_k.astype(np.int8)
            y_prev = y if y_last is None else y_last
            y_last = np.where(m_k, y, y_prev)
            damage += G * softplus(Z) * alive
            # escalation of earlier starters (natural course after the start)
            esc = treated & alive & (cur != 0) & (nz["e"][:, :, k] < sig(pm["e0"] + pm["e_y"] * (y_last - 5)))
            cur = np.where(esc, 0, cur)
            # start decision at step k
            if policy is not None:
                lam = sig(p["a0"] + gamma * (p["a_dy"] * (y_last - y_prev) + p["a_y"] * (y_last - 5)
                                             + p["a_lac"] * zscore(self.lac[None, :, k], self.lac[:, 0])
                                             + p["a_ne"] * self.ne[None, :, k]) + p["a_cul"] * self.cul_known[None, :, k])
                at_risk = alive & ~treated
                nat_new = at_risk & (nz["a"][:, :, k] < lam)
                cp = np.cumsum(self.class_probs(y_last, k, gc), -1)
                c_draw = (nz["c"][..., None] > cp[..., :NC - 1]).sum(-1)
                s_pol, c_pol = policy(k, dict(y_last=y_last, y_prev=y_prev, m_k=m_k, at_risk=at_risk, nat_start=nat_new,
                                              nat_cls=c_draw))
                new = at_risk & (nat_new if s_pol is None else s_pol)
                c_new = c_draw if c_pol is None else c_pol
                cls0 = np.where(new, c_new, cls0)
                cur = np.where(new, c_new, cur)
            elif start is None:
                lam = sig(p["a0"] + gamma * (p["a_dy"] * (y_last - y_prev) + p["a_y"] * (y_last - 5)
                                             + p["a_lac"] * zscore(self.lac[None, :, k], self.lac[:, 0])
                                             + p["a_ne"] * self.ne[None, :, k]) + p["a_cul"] * self.cul_known[None, :, k])
                new = alive & ~treated & (nz["a"][:, :, k] < lam)
            else:
                new = alive & ~treated & (k == start)
            if policy is None and new.any():
                if cls is None:
                    cp = np.cumsum(self.class_probs(y_last, k, gc), -1)
                    c_nat = (nz["c"][..., None] > cp[..., :NC - 1]).sum(-1)
                else:
                    c_nat = np.full((rep, n), cls)
                cls0 = np.where(new, c_nat, cls0)
                cur = np.where(new, c_nat, cur)
            start_step = np.where(new, k, start_step)
            treated |= new
            cov = np.where(treated, COVER[np.clip(cur, 0, NC - 1), O], 0.0)
            harm_acc += np.where(treated & alive, hcls[np.clip(cur, 0, NC - 1)], 0.0)
            mrsa_acc += (treated & alive & ((cur == 0) | (cur == 2))).astype(float)
            h = sig(p["h0"] + p["h_y"] * (y - 5) + p["h_age"] * (self.age[None, :] - 65) + p["h_ne"] * self.ne[None, :, k])
            die = alive & (nz["d"][:, :, k] < h)
            death_step = np.where(die, k, death_step)
            alive &= ~die
            dr = self.r[:, min(k + 1, K - 1)] - self.r[:, k]
            Z = (p["rho"] * Z + G * (p["grow"] + p["grow_ne"] * self.ne[None, :, k] - p["kill"] * cov)
                 - (1 - G) * p["drift"] + p["z_dr"] * dr[None, :] + p["z_eps"] * nz["ze"][:, :, k])
        y_end = self.sofa[None, :, K - 1] + 2 * softplus(Z)
        s30 = sig(p["s0"] - p["s_y"] * (y_end - 5) - p["s_age"] * (self.age[None, :] - 65)
                  - p["harm"] * (1 - G) * harm_acc - pm["harm_v"] * self.tox[None, :] * mrsa_acc - p["s_c"] * damage / K)
        surv30 = alive & (nz["f"] < s30)
        return dict(G=G, O=O, start=start_step, cls=cls0, death=death_step, surv30=surv30, p30=alive * s30, Y=Y,
                    meas=meas), nz


def calibrate(w, gamma, gamma_c, seed=7):
    p = w.p
    p["a0"], p["h0"], p["s0"] = -3.0, -6.0, 2.0
    _, nz = w.run(np.random.default_rng(seed), start=K, rep=2)

    def bisect(key, lo, hi, f, target, increasing=True):
        for _ in range(28):
            p[key] = (lo + hi) / 2
            v = f()
            if (v < target) == increasing:
                lo = p[key]
            else:
                hi = p[key]
        p[key] = (lo + hi) / 2

    nat = lambda: w.run(nz, None, None, gamma, gamma_c=gamma_c)[0]                 # noqa: E731
    for _ in range(3):
        bisect("a0", -9, 2, lambda: (nat()["start"] < K).mean(), TARGET["treated_48h"])
        bisect("h0", -12, 0, lambda: (nat()["death"] <= K - 1).mean(), TARGET["death_48h"])
        bisect("s0", -3, 8, lambda: nat()["surv30"].mean(), 1 - TARGET["death_30d"])
        for _ in range(4):
            r = nat()
            c = r["cls"][r["start"] < K]
            share = np.array([(c == j).mean() for j in range(NC)])
            w.pm["c0"] = w.pm["c0"] + np.log(CLASS_SHARE / np.maximum(share, 1e-4))


def truth(w, gamma, gamma_c, seed=11):
    _, nz = w.run(np.random.default_rng(seed), start=K, rep=R_TRUTH)
    out = np.zeros((w.n, N_REG), np.float32)
    for s in range(K):
        for a in range(NA):
            out[:, s * NA + a] = w.run(nz, start=s, cls=a)[0]["surv30"].mean(0)
    out[:, K * NA] = w.run(nz, start=K)[0]["surv30"].mean(0)
    for a in range(NA):
        out[:, K * NA + 1 + a] = w.run(nz, start=None, cls=a, gamma=gamma, gamma_c=gamma_c)[0]["surv30"].mean(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=",".join(SCEN))
    args = ap.parse_args()
    t0 = time.time()
    coh, X, _, _ = load_real()
    meta = {}
    for name in args.scenarios.split(","):
        gamma, gamma_c = SCEN[name]
        w = WorldMC(coh, X, dict(P), PM)
        calibrate(w, gamma, gamma_c)
        tr = truth(w, gamma, gamma_c)
        draws = {k: [] for k in ("start", "cls", "death", "surv30", "Y", "meas", "G", "O")}
        for d in range(DRAWS):
            r, _ = w.run(np.random.default_rng(1000 + d), gamma=gamma, gamma_c=gamma_c)
            for k in draws:
                draws[k].append(r[k][0])
        draws = {k: np.stack(v) for k, v in draws.items()}
        np.savez_compressed(SIM / f"{name}.npz", **draws, truth_surv30=tr, gamma=gamma)
        meta[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in {**w.p, **w.pm}.items()}
        pop = tr.mean(0)
        st, c = draws["start"][0], draws["cls"][0]
        print(f"== {name}: P(G) {w.pG.mean():.2f}; P(O=M,R,S | G=1) {np.round((w.pO * w.pG[:, None]).sum(0) / w.pG.sum(), 2)}; "
              f"treated48 {(st < K).mean():.2f}; death48 {(draws['death'][0] <= K - 1).mean():.3f}; "
              f"death30 {1 - draws['surv30'][0].mean():.3f}")
        print("   class shares among starters " + " ".join(f"{'ABCDE'[j]} {(c[st < K] == j).mean():.3f}" for j in range(NC)))
        for a in range(NA):
            print(f"   truth class {'ABCD'[a]}: s=0 {pop[a]:.3f}  s=2 {pop[2 * NA + a]:.3f}  s=4 {pop[4 * NA + a]:.3f}  "
                  f"s=8 {pop[8 * NA + a]:.3f}  s=15 {pop[15 * NA + a]:.3f} | natural timing d_a {pop[K * NA + 1 + a]:.3f}")
        print(f"   truth never {pop[K * NA]:.3f}; best regime "
              f"{'never' if pop[:K * NA + 1].argmax() == K * NA else divmod(int(pop[:K * NA + 1].argmax()), NA)}")
        # naive confounding check: early A vs early D
        sv = draws["surv30"][0]
        e = st <= 1
        print(f"   naive survival, start <= 6 h: A {sv[e & (c == 0)].mean():.3f} D {sv[e & (c == 3)].mean():.3f} | truth window "
              f"0-6h A {pop[[0, NA]].mean():.3f} D {pop[[3, NA + 3]].mean():.3f}  ({time.time() - t0:.0f}s)", flush=True)
    old = json.loads((SIM / "meta_mc.json").read_text()) if (SIM / "meta_mc.json").exists() else {}
    (SIM / "meta_mc.json").write_text(json.dumps({**old, **meta}, indent=1))


if __name__ == "__main__":
    main()
