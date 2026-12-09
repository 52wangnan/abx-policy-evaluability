"""Supplementary analyses S1-S3 of the evaluability benchmark (plan section 11.14). Aggregate output only.

S1  less conservative offline RL, learned in the same replicate with the same seeds as evalbench.replicate:
    BCQ-style thresholds 0.1 / 0.03 / 0.01 on the fqi_deep Q (main analysis 0.3), class-only BCQ (wait always allowed,
    start classes restricted to b(c) / max b >= 0.3), CQL-style alpha 0.1 / 0.02 (main analysis 0.5).
S2  per-decision DR with truncated cumulative weights: Ionides-type cap sqrt(m) x per-step mean weight ("_trunc") and a
    fixed cap of 100 ("_cap100"); single-step weights of class-at-start policies truncated by the same rules.
S3  behaviour model by gradient boosting (two parts, same features, folds and floors as evalbench.behaviour);
    in the benchmark as a check ("_hgbbeh"); on MIMIC-IV in run_supp_real.py.
Truth and point estimates of the standard policies come from the stored benchmark rows; the recomputed untruncated DR
and the clinician's truth are checked against them.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import evalbench as eb
import sim_policy as sp
from semisynth_timing import K

S1_BCQ = (0.1, 0.03, 0.01)
S1_CQL = (0.1, 0.02)
CAP = 100.0


# ------------------------------------------------------------------ S3: behaviour model by gradient boosting
def hgb_clf():
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0,
                                          random_state=0)


def behaviour_hgb(d, act, tr, te):
    """As evalbench.behaviour (P(start | H_k) x P(class | H_k, start)), each part by gradient boosting."""
    ii, kk = eb.at_rows(act, tr, lambda x: x >= 0)
    a = act[ii, kk]
    ms = hgb_clf().fit(d.F[ii, kk], (a > 0).astype(int))
    s = a > 0
    mc = hgb_clf().fit(d.F[ii[s], kk[s]], a[s] - 1)
    Xt = d.F[te].reshape(-1, d.F.shape[-1])
    p_start = ms.predict_proba(Xt)[:, 1]
    pc = np.zeros((len(Xt), 5))
    pc[:, mc.classes_] = mc.predict_proba(Xt)
    bp = np.column_stack([1 - p_start, p_start[:, None] * pc])
    return np.maximum(bp.reshape(len(te), K, eb.NACT), 1e-6)


def bp_hgb_crossfit(d, act, nu):
    """Cross-fitted on the folds of the Nuisance object nu (same folds as its logistic behaviour model)."""
    bp = np.full((d.n, K, eb.NACT), 1.0 / eb.NACT)
    for f in (0, 1):
        tr, te = nu.folds[1 - f], nu.folds[f]
        bp[te] = behaviour_hgb(d, act, tr, te)
    return bp


# ------------------------------------------------------------------ S2: truncated-weight DR
def truncate(w, m, rule):
    """w (m, K) cumulative weights of the evaluation patients; caps per step."""
    cap = np.sqrt(m) * w.mean(0, keepdims=True) if rule == "trunc" else CAP
    return np.minimum(w, cap)


def dr_full(d, act, B, variants, nu):
    """Per-decision DR for full-process policies. variants: {suffix: (pi, bp)}. For each suffix and outcome model:
    untruncated, Ionides-truncated and capped DR. Returns (estimates, {suffix: (ESS, mean final weight)})."""
    m, a, y = len(B), act[B], d.y[B].astype(float)
    at, ac = a >= 0, np.clip(a, 0, eb.NACT - 1)
    R = np.zeros((m, K))
    R[np.arange(m), eb.terminal(d)[B]] = y
    se = lambda v: v.std(ddof=1) / np.sqrt(m)                                  # noqa: E731
    out, diag, qcache = {}, {}, {}
    for suf, (pi, bp) in variants.items():
        p_obs = np.take_along_axis(pi[B], ac[..., None], -1)[..., 0]
        b_obs = np.take_along_axis(bp[B], ac[..., None], -1)[..., 0]
        w0 = np.cumprod(np.where(at, p_obs / np.maximum(b_obs, eb.B_MIN), 1.0), 1)
        W = w0[:, -1]
        diag[suf] = (W.sum() ** 2 / max((W ** 2).sum(), 1e-12), float(W.mean()))
        ws = {"": w0, "_trunc": truncate(w0, m, "trunc"), "_cap100": truncate(w0, m, "cap")}
        for kd in nu.Qs:
            key = (id(pi), kd)
            if key not in qcache:
                qcache[key] = nu.wait_values(kd, pi)
            Qall = np.concatenate([qcache[key][B][..., None], nu.Qs[kd][B]], -1)
            Vpi = (pi[B] * Qall).sum(-1)
            Qobs = np.take_along_axis(Qall, ac[..., None], -1)[..., 0]
            for tsuf, w in ws.items():
                w_prev = np.concatenate([np.ones((m, 1)), w[:, :-1]], 1)
                phi = np.where(at, w_prev * Vpi - w * Qobs + w * R, 0.0).sum(1)
                out[f"DR_{kd}{suf}{tsuf}"] = (phi.mean(), se(phi), phi.mean() - y.mean(), se(phi - y))
    return out, diag


def dr_nat(d, act, B, rec, nu, bps):
    """Single-step AIPW for class-at-start policies; bps: {suffix: bp}."""
    m, y = len(B), d.y[B].astype(float)
    st = (d.start[B] < K) & (d.cls[B] >= 0)
    S, c, r = np.minimum(d.start[B], K - 1), d.cls[B], rec[B]
    match = st & (c == r)
    se = lambda v: v.std(ddof=1) / np.sqrt(m)                                  # noqa: E731
    out, diag = {}, {}
    for suf, bp in bps.items():
        b = bp[B, S]
        pic = b[:, 1:6] / np.maximum(b[:, 1:6].sum(1, keepdims=True), 1e-9)
        pr = np.maximum(pic[np.arange(m), r], eb.B_MIN)
        wt = np.where(match, 1.0 / pr, 0.0)
        W = np.where(st, wt, 1.0)
        diag[suf] = (W.sum() ** 2 / (W ** 2).sum(), float(W.mean()))
        wts = {"": wt, "_trunc": np.minimum(wt, np.sqrt(m) * W.mean()), "_cap100": np.minimum(wt, CAP)}
        for kd in nu.Qs:
            q = nu.Qs[kd][B, S][np.arange(m), r]
            for tsuf, ww in wts.items():
                aipw = np.where(st, q + ww * (y - q), y)
                out[f"DR_{kd}{suf}{tsuf}"] = (aipw.mean(), se(aipw), aipw.mean() - y.mean(), se(aipw - y))
    return out, diag


# ------------------------------------------------------------------ S1: less conservative offline RL
def s1_policies(hd):
    def bcq(tau):
        def f(k, Phi, beh, qs):
            b5 = beh[:, :5]
            return np.where(b5 / b5.max(1, keepdims=True) >= tau, hd["fqi_deep"](Phi)[:, :5], -np.inf).argmax(1)
        return f

    def bcq_class(k, Phi, beh, qs):
        ok = beh[:, 1:5] / np.maximum(beh[:, 1:6].max(1, keepdims=True), 1e-12) >= eb.BCQ_RATIO
        mask = np.column_stack([np.ones(len(Phi), bool), ok])
        return np.where(mask, hd["fqi_deep"](Phi)[:, :5], -np.inf).argmax(1)

    def greedy(name):
        return lambda k, Phi, beh, qs: hd[name](Phi)[:, :5].argmax(1)

    out = {f"bcq_{t}": ("full", bcq(t)) for t in S1_BCQ}
    out["bcq_class"] = ("full", bcq_class)
    out.update({f"cql_{a}": ("full", greedy(f"cql{a}")) for a in S1_CQL})
    return out


# ------------------------------------------------------------------ one replicate
def replicate_supp(scen, draw, nsub=None, R=8):
    w, g, gc = sp.make_world(scen)
    d = sp.Data(scen, draw)
    act = eb.actions(d)
    rng = np.random.default_rng(100 + draw)
    pool = np.arange(d.n) if nsub is None else np.sort(rng.choice(d.n, nsub, replace=False))
    perm = rng.permutation(pool)
    A, B = np.sort(perm[: len(pool) // 2]), np.sort(perm[len(pool) // 2:])
    # standard policies: same calls, order and seeds as evalbench.replicate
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
    for al in S1_CQL:                                            # S1: weaker CQL-style penalties
        hd[f"cql{al}"] = eb.fqi(Phi_deep, act, d, A, cql=al, seed=draw)
    var = s1_policies(hd)
    nu = eb.Nuisance(d, act, B, {"lin": Phi_lin, "hgb": Phi_lin, "deep": Phi_deep}, seed=draw)
    bp_h = bp_hgb_crossfit(d, act, nu)
    Xadj = np.concatenate([d.F[:, 0], d.pre[:, -1]], 1)
    nzR = w.run(np.random.default_rng(7000 + draw), start=K, rep=R)[1]

    def truth(pol):
        pol.reset(R, w.n)
        r, _ = w.run(nzR, gamma=g, gamma_c=gc, policy=pol)
        return float(r["p30"][:, B].mean())

    def full_pa(nm, kind, fn):
        Phi = Phi_lin if nm == "fqi_lin" else Phi_deep
        if kind == "regime":
            s, c = fn(Phi[:, 0], Bnet[:, 0], Qnet[:, 0])
            return np.where(np.arange(K)[None, :] == s[:, None], 1 + c[:, None], 0)
        return fn(None, Phi.reshape(-1, Phi.shape[-1]), Bnet.reshape(-1, eb.NACT), Qnet.reshape(-1, 5)).reshape(d.n, K)

    n = len(pool)
    v_clin = truth(sp.Policy(d))
    rows = [dict(scenario=scen, draw=draw, n=n, policy="clinician", family="check", estimator="truth", est=v_clin)]

    def add(nm, fam, res, diag, tv=np.nan, start48=np.nan):
        e0 = diag.get("", (res.get("_ess"), res.get("_wmean")))
        e1 = diag.get("_hgbbeh", (np.nan, np.nan))
        for est, v in res.items():
            if est.startswith("_"):
                continue
            val, se_, gn, seg = v
            rows.append(dict(scenario=scen, draw=draw, n=n, policy=nm, family=fam, estimator=est, est=val, se=se_,
                             est_gain=gn, se_gain=seg, truth=tv, true_gain=tv - v_clin, start48=start48,
                             ess=e0[0], wmean=e0[1], ess_hgbbeh=e1[0], wmean_hgbbeh=e1[1]))

    for nm, (kind, fn) in pols.items():                          # S2 and S3 check on the standard policies
        if kind in ("regime", "full"):
            pa = full_pa(nm, kind, fn)
            pi = eb.pi_onehot(pa)
            res, diag = dr_full(d, act, B, {"": (pi, nu.bp), "_hgbbeh": (pi, bp_h)}, nu)
            add(nm, "std", res, diag, start48=float((pa[B] > 0).any(1).mean()))
        else:
            Phi = Phi_lin if nm == "fqi_lin" else Phi_deep
            S, ix = np.minimum(d.start, K - 1), np.arange(d.n)
            rec = fn(None, Phi[ix, S], Bnet[ix, S], Qnet[ix, S])
            res, diag = dr_nat(d, act, B, rec, nu, {"": nu.bp, "_hgbbeh": bp_h})
            add(nm, "std", res, diag)
    pa = np.where(np.arange(K)[None, :] == 0, 1, 0) * np.ones((d.n, 1), int)
    pi = eb.pi_onehot(pa)
    res, diag = dr_full(d, act, B, {"": (pi, nu.bp), "_hgbbeh": (pi, bp_h)}, nu)
    add("forced_s0_A", "std", res, diag, start48=1.0)
    res, diag = dr_full(d, act, B, {"": (eb.pi_deadline(nu.bp), nu.bp), "_hgbbeh": (eb.pi_deadline(bp_h), bp_h)}, nu)
    add("deadline_6h_A", "std", res, diag)
    for nm, (kind, fn) in var.items():                           # S1 variants: truth and every estimator
        tv = truth(eb.SimPol(d, enc, kind, fn, False, nm))
        pa = full_pa(nm, kind, fn)
        pi = eb.pi_onehot(pa)
        res = eb.ope_full(d, act, B, pi, nu, Xadj)
        ext, _ = dr_full(d, act, B, {"": (pi, nu.bp)}, nu)
        res.update({k: v for k, v in ext.items() if k.endswith(("_trunc", "_cap100"))})
        add(nm, "s1", res, {}, tv=tv, start48=float((pa[B] > 0).any(1).mean()))
    return rows
