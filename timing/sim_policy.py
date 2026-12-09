"""Execute any history-dependent policy in the semi-synthetic worlds and obtain its true value (plan section 11).

A Policy object is called by WorldMC.run at every step k with the simulated state; it rebuilds the analysis
features of step k exactly as the analysis does (natpol.raw_stack layout, standardized with the factual draw's
mean and sd), keeps the history, and returns (start decision or None, class or None). None keeps the natural
decision drawn with the same noise. True value = mean expected 30-day survival (p30) over R fresh noise replicates.
Run with --test for the consistency checks. Aggregate output only.
"""
import argparse

import numpy as np

import natpol as npl
from semisynth_het import HET, P_HET, PM_HET, SCEN as SCEN_HET, WorldHet
from semisynth_multiclass import NA, NC, PM, SCEN as SCEN_MC, WorldMC, calibrate
from semisynth_lowtime import LOWTIME
from semisynth_timing import PRE, SIM, K, P, load_real

SCEN = {**SCEN_MC, **SCEN_HET, **{k: v[1] for k, v in LOWTIME.items()}}


def make_world(scen):
    if scen in LOWTIME:                                          # realistic-timing scenarios (section 11.10)
        import json
        from semisynth_lowtime import META, build
        return build(scen, json.loads(META.read_text())[scen]["m"])
    coh, X, _, _ = load_real()
    gamma, gamma_c = SCEN[scen]
    if scen.startswith(("het", "lin")):
        w = WorldHet(coh, X, dict(P_HET), PM_HET, HET, form=scen.split("_")[0])
    else:
        w = WorldMC(coh, X, dict(P), PM)
    calibrate(w, gamma, gamma_c)
    return w, gamma, gamma_c


def factual_noise(w, draw):
    return w.run(np.random.default_rng(1000 + draw), start=K, rep=1)[1]


class Data:
    """Factual draw of any scenario in the analysis layout, plus the feature transform used by policies."""

    def __init__(self, scen, draw):
        ctx = np.load(SIM / "context.npz")
        z = np.load(SIM / f"{scen}.npz")
        Y, meas = z["Y"][draw].astype(float), z["meas"][draw].astype(bool)
        raw = npl.raw_stack(ctx, Y, meas)
        flat = raw.reshape(-1, raw.shape[-1])
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-9
        self.F = ((raw - self.mu) / self.sd).astype(np.float32)
        X = ctx["X"].astype(float)
        self.pre = npl.std(np.concatenate([X[:, :PRE], ctx["M"][:, :PRE].astype(float)], -1)).astype(np.float32)
        self.R, self.lacm, self.cul = npl.real_parts(ctx)
        self.start = z["start"][draw].astype(int)
        self.cls = z["cls"][draw].astype(int)
        self.death = z["death"][draw].astype(int)
        self.y = z["surv30"][draw].astype(float)
        self.n = len(self.y)

    def step_features(self, k, y_last, y_prev, m_k, last_k):
        rep, n = y_last.shape
        real = np.broadcast_to(self.R[None, :, k], (rep, n, self.R.shape[-1]))
        sim = np.stack([np.broadcast_to(self.lacm[None, :, k], (rep, n)), y_last, y_last - y_prev, m_k.astype(float),
                        k - last_k, np.broadcast_to(self.cul[None, :, k], (rep, n)), np.full((rep, n), k / K)], -1)
        return ((np.concatenate([real, sim], -1) - self.mu) / self.sd).astype(np.float32)


class Policy:
    """Base policy: natural behaviour. Subclasses override decide(k, st) using self.hist (list of (rep, n, d))."""
    name = "clinician"

    def __init__(self, data):
        self.data = data

    def reset(self, rep, n):
        self.hist, self.last_k = [], np.zeros((rep, n))

    def __call__(self, k, st):
        self.last_k = np.where(st["m_k"], k, self.last_k)
        self.hist.append(self.data.step_features(k, st["y_last"], st["y_prev"], st["m_k"], self.last_k))
        return self.decide(k, st)

    def decide(self, k, st):
        return None, None


class Forced(Policy):
    def __init__(self, data, s, a):
        super().__init__(data)
        self.s, self.a, self.name = s, a, f"forced_s{s}_{'ABCD'[a]}"

    def decide(self, k, st):
        shape = st["at_risk"].shape
        return np.full(shape, k == self.s), np.full(shape, self.a)


class NaturalClass(Policy):
    """Clinician keeps the timing; class from fn(k, hist, rows) for units starting now (fn sees the history)."""

    def __init__(self, data, fn, name):
        super().__init__(data)
        self.fn, self.name = fn, name

    def decide(self, k, st):
        c = st["nat_cls"].copy()
        rows = st["nat_start"]
        if rows.any():
            c[rows] = self.fn(k, self.hist, rows)
        return None, c


class Deadline(Policy):
    """Natural start; units not started by step s start at s with class a."""

    def __init__(self, data, s, a):
        super().__init__(data)
        self.s, self.a, self.name = s, a, f"deadline_s{s}_{'ABCD'[a]}"

    def decide(self, k, st):
        if k != self.s:
            return None, None
        force = st["at_risk"] & ~st["nat_start"]
        return st["nat_start"] | force, np.where(force, self.a, st["nat_cls"])


def policy_value(w, gamma, gamma_c, policy, R=8, seed=0):
    nz = w.run(np.random.default_rng(seed), start=K, rep=R)[1]
    policy.reset(R, w.n)
    r, _ = w.run(nz, gamma=gamma, gamma_c=gamma_c, policy=policy)
    return float(r["p30"].mean()), r


def test(scen="mc_high", draw=0):
    w, g, gc = make_world(scen)
    d = Data(scen, draw)
    nz = factual_noise(w, draw)
    ref, _ = w.run(nz, gamma=g, gamma_c=gc)
    pol = Policy(d)
    pol.reset(1, w.n)
    r, _ = w.run(nz, gamma=g, gamma_c=gc, policy=pol)
    same = all(np.array_equal(ref[k], r[k]) for k in ("start", "cls", "death", "surv30"))
    print(f"   [1] natural policy reproduces the plain run: {same}")
    saved = all(np.array_equal(r[k][0], d.__dict__[a]) for k, a in (("start", "start"), ("cls", "cls"), ("death", "death")))
    print(f"   [2] plain run reproduces the saved factual draw (start, class, death): {saved}")
    Fsim = np.stack(pol.hist, 2)[0]                                # (n, K, d)
    print(f"   [3] in-loop features vs analysis features: max |diff| {np.abs(Fsim - d.F).max():.2e}")
    nzR = w.run(np.random.default_rng(3), start=K, rep=4)[1]
    a_, _ = w.run(nzR, start=4, cls=1, gamma=g, gamma_c=gc)
    fp = Forced(d, 4, 1)
    fp.reset(4, w.n)
    b_, _ = w.run(nzR, gamma=g, gamma_c=gc, policy=fp)
    print(f"   [4] forced (s=4, B) policy equals forced run: {np.array_equal(a_['surv30'], b_['surv30'])}")
    v_nat, _ = policy_value(w, g, gc, Policy(d), R=8)
    v_dl, _ = policy_value(w, g, gc, Deadline(d, 2, 0), R=8)
    print(f"   [5] true values (R = 8): clinician {100 * v_nat:.2f}; deadline 6 h with A {100 * v_dl:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--scenario", default="mc_high")
    a = ap.parse_args()
    if a.test:
        test(a.scenario)
