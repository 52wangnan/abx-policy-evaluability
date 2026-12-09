"""Robustness analysis 2 for the evaluability benchmark (plan section 11.10): FQE / DM intervals by refit bootstrap.

For one replicate (scenario, draw, n) the policies are re-learned on half A exactly as in evalbench.replicate
(deterministic seeds) and the FQE / DM point estimates on half B are recomputed and checked against the stored
benchmark rows. Then NB bootstrap resamples of B's patients are drawn; in each, the whole FQE pipeline is refit
(two folds by patient, so a resampled patient never sits in both folds: start-value models, behaviour model for the
deadline policy, policy-specific backward wait regressions) and the value and gain over the clinician recomputed.
Output per policy x FQE kind: refit-bootstrap SE of the value and of the gain, and 2.5% / 97.5% quantiles of the
bootstrap gains. Truth and point estimates come from the stored benchmark rows. Aggregate output only.
"""
import numpy as np

import evalbench as eb
import sim_policy as sp
from semisynth_timing import K

KINDS = ("lin", "hgb", "deep")


def learn(scen, draw, nsub):
    """Re-learn the policies of evalbench.replicate (same order and seeds)."""
    d = sp.Data(scen, draw)
    act = eb.actions(d)
    rng = np.random.default_rng(100 + draw)
    pool = np.arange(d.n) if nsub is None else np.sort(rng.choice(d.n, nsub, replace=False))
    perm = rng.permutation(pool)
    A, B = np.sort(perm[: len(pool) // 2]), np.sort(perm[len(pool) // 2:])
    enc = eb.fit_encoder(d, A, act, seed=draw)
    E, Bnet, Qnet = eb.encode(enc, d.pre, d.F)
    Phi_deep, Phi_lin = np.concatenate([E, d.F], -1), d.F
    sm_deep = eb.StartModel("lin", Phi_deep, d, A)
    hd = {"fqi_deep": eb.fqi(Phi_deep, act, d, A, seed=draw),
          "fqi_cql": eb.fqi(Phi_deep, act, d, A, cql=eb.CQL_ALPHA, seed=draw),
          "fqi_lin": eb.fqi(Phi_lin, act, d, A, seed=draw), "sm_deep": sm_deep,
          "ice0": eb.ice_regimes(Phi_deep, act, d, A, sm_deep)}
    stA = A[(d.start[A] < K) & (d.cls[A] >= 0)]
    hd["best_single"] = int(Qnet[stA, np.minimum(d.start[stA], K - 1), :4].mean(0).argmax())
    pols = eb.make_policies(hd)
    full, nat = {}, {}
    for nm, (kind, fn) in pols.items():
        Phi = Phi_lin if nm == "fqi_lin" else Phi_deep
        if kind == "regime":
            s, c = fn(Phi[:, 0], Bnet[:, 0], Qnet[:, 0])
            full[nm] = np.where(np.arange(K)[None, :] == s[:, None], 1 + c[:, None], 0)
        elif kind == "full":
            full[nm] = fn(None, Phi.reshape(-1, Phi.shape[-1]), Bnet.reshape(-1, eb.NACT),
                          Qnet.reshape(-1, 5)).reshape(d.n, K)
        else:
            S, ix = np.minimum(d.start, K - 1), np.arange(d.n)
            nat[nm] = fn(None, Phi[ix, S], Bnet[ix, S], Qnet[ix, S])
    full["forced_s0_A"] = np.where(np.arange(K)[None, :] == 0, 1, 0) * np.ones((d.n, 1), int)
    X = {"lin": Phi_lin, "hgb": Phi_lin, "deep": Phi_deep}
    return d, act, B, X, full, nat


def fqe_all(d, act, units, folds, X, full, nat):
    """FQE values (full-process policies, incl. the deadline) and DM values (class policies) for the multiset
    `units` (B or a bootstrap resample) with the given patient folds [f0, f1] (multisets of units).
    Returns {(policy, kind): (value, gain)}."""
    n = d.n
    bp = np.full((n, K, eb.NACT), 1.0 / eb.NACT)
    Qs_f = {kd: [None, None] for kd in X}
    for f in (0, 1):
        tr, te = folds[1 - f], np.unique(folds[f])
        bp[te] = eb.behaviour(d, act, tr, te)
        both = np.unique(np.concatenate([tr, te]))
        for kd, Xk in X.items():
            sm = eb.StartModel("hgb" if kd == "hgb" else "lin", Xk, d, tr)
            q = np.zeros((n, K, 5))
            q[both] = sm.predict(Xk[both].reshape(-1, Xk.shape[-1])).reshape(len(both), K, 5)
            Qs_f[kd][f] = q
    fold_of = np.full(n, -1)
    for f in (0, 1):
        fold_of[np.unique(folds[f])] = f
    y = d.y[units].astype(float)
    pis = {nm: eb.pi_onehot(pa) for nm, pa in full.items()}
    pis["deadline_6h_A"] = eb.pi_deadline(bp)
    out = {}
    for kd, Xk in X.items():
        Qs_te = np.zeros((n, K, 5))
        for f in (0, 1):
            te = np.unique(folds[f])
            Qs_te[te] = Qs_f[kd][f][te]
        for nm, pi in pis.items():
            V0 = np.zeros(n)
            for f in (0, 1):
                tr, te = folds[1 - f], np.unique(folds[f])
                both = np.unique(np.concatenate([tr, te]))
                Qs, Qw_f = Qs_f[kd][f], np.zeros((n, K))
                for k in range(K - 1, -1, -1):
                    rows = tr[act[tr, k] == 0]
                    if k == K - 1:
                        tgt = d.y[rows].astype(float)
                    else:
                        Qall = np.concatenate([Qw_f[rows, k + 1, None], Qs[rows, k + 1]], -1)
                        tgt = (pi[rows, k + 1] * Qall).sum(1) * (d.death[rows] > k)
                    if len(rows) >= 20 and np.ptp(tgt) > 0:
                        Qw_f[both, k] = np.clip(eb.regressor(kd).fit(Xk[rows, k], tgt).predict(Xk[both, k]), 0, 1)
                    else:
                        Qw_f[both, k] = tgt.mean() if len(rows) else 0.0
                Qall0 = np.concatenate([Qw_f[te, 0, None], Qs[te, 0]], -1)
                V0[te] = (pi[te, 0] * Qall0).sum(1)
            v = V0[units].mean()
            out[(nm, f"FQE_{kd}")] = (v, v - y.mean())
        st = (d.start[units] < K) & (d.cls[units] >= 0)
        S = np.minimum(d.start[units], K - 1)
        for nm, rec in nat.items():
            q = Qs_te[units, S, rec[units]]
            dm = np.where(st, q, y)
            out[(nm, f"FQE_{kd}")] = (dm.mean(), dm.mean() - y.mean())
    return out


def split_folds(units, rng):
    """Two folds by patient: every copy of a resampled patient goes to the same fold."""
    u = np.unique(units)
    perm = rng.permutation(u)
    f0 = np.isin(units, perm[: len(u) // 2])
    return [np.sort(units[f0]), np.sort(units[~f0])]


def refit_bootstrap(scen, draw, nsub=None, NB=50, seed=0, log=print):
    import time
    t0 = time.time()
    d, act, B, X, full, nat = learn(scen, draw, nsub)
    perm = np.random.default_rng(draw).permutation(B)          # the folds of evalbench.Nuisance(seed=draw)
    folds = [np.sort(perm[: len(B) // 2]), np.sort(perm[len(B) // 2:])]
    point = fqe_all(d, act, B, folds, X, full, nat)
    log(f"   [{scen} {draw}] point estimates ({time.time() - t0:.0f}s)")
    rng = np.random.default_rng(5000 + draw + seed)
    boots = []
    for b in range(NB):
        ub = B[rng.integers(0, len(B), len(B))]
        boots.append(fqe_all(d, act, ub, split_folds(ub, rng), X, full, nat))
        if b == 0:
            log(f"   [{scen} {draw}] first bootstrap replicate ({time.time() - t0:.0f}s)")
    rows = []
    for key, (v, g) in point.items():
        bv = np.array([bt[key][0] for bt in boots])
        bg = np.array([bt[key][1] for bt in boots])
        rows.append(dict(scenario=scen, draw=draw, n=len(B) * 2 if nsub is None else nsub, policy=key[0],
                         estimator=key[1], est_check=v, gain_check=g, se_refit=bv.std(ddof=1), se_gain_refit=bg.std(ddof=1),
                         gain_q025=np.quantile(bg, 0.025), gain_q975=np.quantile(bg, 0.975), nb=NB))
    return rows
