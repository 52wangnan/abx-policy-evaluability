"""Evaluability benchmark: learned AI antibiotic policies x off-policy evaluation (OPE) methods vs known truth (section 11).

One replicate (scenario, draw, sample size):
  the factual draw (optionally a random subsample) is split into half A (policy learning) and half B (evaluation);
  encoder: GRU over the pre-t0 trajectory and the post-t0 panel, trained on A with a behaviour head (wait or start
    with class A-E at each step at risk) and a start-outcome head (30-day survival when starting with class c);
  policies learned on A:
    replace the clinician: t4_ice (T4-style individualized static regime: ICE values of every (start step, class)
      regime at t0, argmax), fqi_lin (FQI, linear features), fqi_deep (FQI on the GRU representation), fqi_cql and
      fqi_bcq (conservative / support-constrained versions of fqi_deep);
    clinician in the loop: natpol_q (supported class with the highest Q at the clinician's start), natpol_bcq,
      best_single (one class for everyone at the clinician's start), deadline_6h_A (clinician's timing, start with A
      at 6 h if not started);
    references: clinician, forced_s0_A (everyone starts A at t0);
  OPE on B with nuisances cross-fitted within B (2 folds): IS, WIS, PDWIS (full-process policies), FQE / DM and
    sequential DR and WDR with linear, HGB and deep (GRU-representation) nuisances, naive concordance (raw and
    adjusted); class policies at the clinician's start use start-point IS / WIS, DM and AIPW;
  truth: each policy executed in the simulator (sim_policy.py), mean expected 30-day survival over B's patients.
Aggregate output only.
"""
import copy
import os

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from torch import nn

import sim_policy as sp
from semisynth_timing import K

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
NACT = 6                                   # 0 wait, 1-5 start with class A-E; learned policies use 0-4
B_MIN, TAU, BCQ_RATIO, CQL_ALPHA, FQI_ITERS, NBOOT = 0.01, 0.05, 0.3, 0.5, 8, 200
NET = dict(hid=48, lr=2e-3, wd=1e-4, bs=256, epochs=40, patience=5, val=0.15)
NUIS = ("lin", "hgb", "deep")
KIND = dict(t4_ice="replace", fqi_lin="replace", fqi_deep="replace", fqi_cql="replace", fqi_bcq="replace",
            natpol_q="loop", natpol_bcq="loop", best_single="loop", deadline_6h_A="loop",
            clinician="ref", forced_s0_A="ref")


# ------------------------------------------------------------------ factual structure
def actions(d):
    """Observed action per (unit, step): -1 not at risk, 0 wait, 1-5 start with class A-E.
    death_step = k means death during step k, after the decision of step k (semisynth_multiclass.run)."""
    k = np.arange(K)[None, :]
    st, de = d.start[:, None], d.death[:, None]
    at = (st >= k) & (de >= k)
    act = np.where(at, 0, -1)
    return np.where(at & (st == k), 1 + np.clip(d.cls[:, None], 0, 4), act)


def terminal(d):
    return np.minimum(np.minimum(d.start, d.death), K - 1)


# ------------------------------------------------------------------ encoder
class Enc(nn.Module):
    def __init__(self, d_pre, d_post, hid):
        super().__init__()
        self.pre_in, self.pre_gru = nn.Sequential(nn.Linear(d_pre, hid), nn.ELU()), nn.GRU(hid, hid, batch_first=True)
        self.post_in, self.post_gru = nn.Sequential(nn.Linear(d_post, hid), nn.ELU()), nn.GRU(hid, hid, batch_first=True)
        self.mix = nn.Sequential(nn.Linear(2 * hid, hid), nn.ELU())
        self.beh, self.qs = nn.Linear(hid, NACT), nn.Linear(hid, 5)

    def forward(self, pre, F):
        _, h0 = self.pre_gru(self.pre_in(pre))
        z = self.post_in(F)
        out, _ = self.post_gru(z, h0)
        e = self.mix(torch.cat([out, z], -1))                     # (m, L, hid), causal in L
        return e, self.beh(e), self.qs(e)


def fit_encoder(d, units, act, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(units)
    nv = int(len(units) * NET["val"])
    va, fi = perm[:nv], perm[nv:]
    enc = Enc(d.pre.shape[-1], d.F.shape[-1], NET["hid"])
    opt = torch.optim.AdamW(enc.parameters(), lr=NET["lr"], weight_decay=NET["wd"])
    pre, F, A = torch.tensor(d.pre), torch.tensor(d.F), torch.tensor(act)
    S = torch.tensor(np.minimum(d.start, K - 1))
    starter = torch.tensor((d.start < K) & (d.cls >= 0))
    Y, C = torch.tensor(d.y, dtype=torch.float32), torch.tensor(np.clip(d.cls, 0, 4))

    def loss(ix):
        ix = torch.as_tensor(ix)
        _, lb, lq = enc(pre[ix], F[ix])
        a = A[ix]
        m = a >= 0
        out = nn.functional.cross_entropy(lb[m], a[m])
        s = starter[ix]
        if s.any():
            b = torch.arange(len(ix))[s]
            out = out + nn.functional.binary_cross_entropy_with_logits(lq[b, S[ix][s], C[ix][s]], Y[ix][s])
        return out

    best, state, bad = np.inf, None, 0
    for _ in range(NET["epochs"]):
        enc.train()
        o = rng.permutation(fi)
        for b in range(0, len(o), NET["bs"]):
            opt.zero_grad()
            loss(o[b:b + NET["bs"]]).backward()
            opt.step()
        enc.eval()
        with torch.no_grad():
            v = loss(va).item()
        if v < best - 1e-5:
            best, state, bad = v, copy.deepcopy(enc.state_dict()), 0
        else:
            bad += 1
            if bad >= NET["patience"]:
                break
    enc.load_state_dict(state)
    enc.eval()
    return enc


def encode(enc, pre, F, chunk=4096):
    E, Bp, Qs = [], [], []
    with torch.no_grad():
        for i in range(0, len(F), chunk):
            e, lb, lq = enc(torch.as_tensor(pre[i:i + chunk]), torch.as_tensor(F[i:i + chunk]))
            E.append(e.numpy())
            Bp.append(torch.softmax(lb, -1).numpy())
            Qs.append(torch.sigmoid(lq).numpy())
    return np.concatenate(E), np.concatenate(Bp), np.concatenate(Qs)


# ------------------------------------------------------------------ outcome models
def at_rows(act, units, cond):
    ii, kk = np.where(cond(act[units]))
    return units[ii], kk


class StartModel:
    """E[Y | H_k, start with class c at k], c = A-E. kind lin/deep: one logistic regression per class;
    hgb: one gradient-boosting classifier on features + class indicator."""

    def __init__(self, kind, X, d, units):
        self.kind = kind
        st = units[(d.start[units] < K) & (d.cls[units] >= 0)]
        Xs, c, y = X[st, d.start[st]], d.cls[st], d.y[st]
        if kind == "hgb":
            self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                    l2_regularization=1.0, random_state=0)
            self.m.fit(np.column_stack([Xs, np.eye(5)[c]]), y)
        else:
            self.m = []
            for a in range(5):
                ya = y[c == a]
                if len(ya) >= 30 and 0 < ya.mean() < 1:
                    self.m.append(LogisticRegression(C=1.0, max_iter=3000).fit(Xs[c == a], ya))
                else:
                    self.m.append(float(ya.mean()) if len(ya) else float(y.mean()))

    def predict(self, Xr):
        """Xr (m, d) -> (m, 5)."""
        if self.kind == "hgb":
            return np.column_stack([self.m.predict_proba(np.column_stack([Xr, np.tile(np.eye(5)[a], (len(Xr), 1))]))[:, 1]
                                    for a in range(5)])
        return np.column_stack([m.predict_proba(Xr)[:, 1] if hasattr(m, "predict_proba") else np.full(len(Xr), m)
                                for m in self.m])


def regressor(kind):
    if kind == "hgb":
        return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0,
                                             random_state=0)
    return Ridge(alpha=1.0)


# ------------------------------------------------------------------ FQI (wait + start A-E; policies use wait + A-D)
def fit_head(Phi, a, target, cql=0.0, seed=0, epochs=300):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Phi))
    nv = int(0.15 * len(Phi))
    va, fi = torch.tensor(perm[:nv]), torch.tensor(perm[nv:])
    X, a, t = torch.tensor(Phi, dtype=torch.float32), torch.tensor(a), torch.tensor(target, dtype=torch.float32)
    h = nn.Linear(Phi.shape[1], NACT)
    opt = torch.optim.Adam(h.parameters(), lr=1e-2, weight_decay=1e-4)

    def loss(ix):
        lg = h(X[ix])
        r = torch.arange(len(ix))
        out = nn.functional.binary_cross_entropy_with_logits(lg[r, a[ix]], t[ix])
        if cql:
            out = out + cql * (torch.logsumexp(lg, -1) - lg[r, a[ix]]).mean()
        return out

    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        opt.zero_grad()
        loss(fi).backward()
        opt.step()
        with torch.no_grad():
            v = loss(va).item()
        if v < best - 1e-6:
            best, state, bad = v, copy.deepcopy(h.state_dict()), 0
        else:
            bad += 1
            if bad >= 20:
                break
    h.load_state_dict(state)

    def predict(P):
        with torch.no_grad():
            return torch.sigmoid(h(torch.tensor(P, dtype=torch.float32))).numpy()
    return predict


def fqi(Phi, act, d, units, iters=FQI_ITERS, cql=0.0, seed=0):
    ii, kk = at_rows(act, units, lambda x: x >= 0)
    a = act[ii, kk]
    wait = a == 0
    alive = d.death[ii] > kk
    pred = fit_head(Phi[ii, kk], a, d.y[ii].astype(float), cql, seed)      # iteration 0: behaviour returns
    for it in range(iters):
        nxt = np.zeros(len(ii))
        cont = wait & (kk < K - 1) & alive
        nxt[cont] = pred(Phi[ii[cont], kk[cont] + 1])[:, :5].max(1)
        tgt = np.where(wait, np.where(kk == K - 1, d.y[ii], nxt), d.y[ii])
        pred = fit_head(Phi[ii, kk], a, tgt, cql, seed + it + 1)
    return pred


def ice_regimes(Phi, act, d, units, sm):
    """T4-style ICE: value at step 0 of every static regime 'wait until s, start with class c at s' (s < K, c A-D).
    Returns (step-0 ridge model, start model) so the choice can be recomputed on simulated histories."""
    n = Phi.shape[0]
    Vnext, ridge0 = None, None
    for j in range(K - 1, -1, -1):
        Vj = np.zeros((n, K, 4))
        Vj[:, j] = sm.predict(Phi[:, j])[:, :4]
        if j < K - 1:
            rows = units[act[units, j] == 0]
            tgt = Vnext[rows, j + 1:].reshape(len(rows), -1) * (d.death[rows] > j)[:, None]
            r = Ridge(alpha=1.0).fit(Phi[rows, j], tgt)
            Vj[:, j + 1:] = np.clip(r.predict(Phi[:, j]).reshape(n, K - j - 1, 4), 0, 1)
            if j == 0:
                ridge0 = r
        Vnext = Vj
    return ridge0


# ------------------------------------------------------------------ policies
def make_policies(hd):
    """kind 'regime': fn(Phi0, beh0, qs0) -> (start step, class) chosen at t0;
    'full': fn(k, Phi, beh, qs) -> action 0 wait / 1-4 start A-D; 'natclass': -> class 0-3 at the clinician's start."""
    def supp(beh):
        return beh[:, 1:5] / np.maximum(beh[:, 1:6].sum(1, keepdims=True), 1e-9)

    def t4(Phi0, beh0, qs0):
        m = len(Phi0)
        V = np.concatenate([hd["sm_deep"].predict(Phi0)[:, None, :4],
                            np.clip(hd["ice0"].predict(Phi0).reshape(m, K - 1, 4), 0, 1)], 1).reshape(m, -1)
        j = V.argmax(1)
        return j // 4, j % 4

    def greedy(name):
        return lambda k, Phi, beh, qs: hd[name](Phi)[:, :5].argmax(1)

    def bcq(k, Phi, beh, qs):
        b5 = beh[:, :5]
        return np.where(b5 / b5.max(1, keepdims=True) >= BCQ_RATIO, hd["fqi_deep"](Phi)[:, :5], -np.inf).argmax(1)

    def natpol_q(k, Phi, beh, qs):
        return np.where(supp(beh) >= TAU, qs[:, :4], -np.inf).argmax(1)

    def natpol_bcq(k, Phi, beh, qs):
        p = supp(beh)
        return np.where(p / p.max(1, keepdims=True) >= BCQ_RATIO, qs[:, :4], -np.inf).argmax(1)

    best = hd["best_single"]
    return {"t4_ice": ("regime", t4), "fqi_lin": ("full", greedy("fqi_lin")), "fqi_deep": ("full", greedy("fqi_deep")),
            "fqi_cql": ("full", greedy("fqi_cql")), "fqi_bcq": ("full", bcq),
            "natpol_q": ("natclass", natpol_q), "natpol_bcq": ("natclass", natpol_bcq),
            "best_single": ("natclass", lambda k, Phi, beh, qs: np.full(len(Phi), best))}


class SimPol(sp.Policy):
    """Runs a learned policy inside the simulator; the encoder reads the simulated history."""

    def __init__(self, data, enc, kind, fn, lin, name):
        super().__init__(data)
        self.enc, self.kind, self.fn, self.lin, self.name = enc, kind, fn, lin, name

    def feats(self, rows):
        Fh = np.stack(self.hist, 2)[rows]                         # (m, k+1, d)
        pre = np.broadcast_to(self.data.pre[None], self.hist[0].shape[:2] + self.data.pre.shape[1:])[rows]
        E, Bp, Qs = encode(self.enc, np.ascontiguousarray(pre), Fh)
        Phi = Fh[:, -1] if self.lin else np.concatenate([E[:, -1], Fh[:, -1]], -1)
        return Phi, Bp[:, -1], Qs[:, -1]

    def decide(self, k, st):
        if self.kind == "natclass":
            rows, c = st["nat_start"], st["nat_cls"].copy()
            if rows.any():
                c[rows] = self.fn(k, *self.feats(rows))
            return None, c
        if self.kind == "regime":
            if k == 0:
                self.s, self.c = np.full(st["at_risk"].shape, K), np.zeros(st["at_risk"].shape, int)
                rows = st["at_risk"]
                self.s[rows], self.c[rows] = self.fn(*self.feats(rows))
            return st["at_risk"] & (self.s == k), self.c
        rows = st["at_risk"]
        start, c = np.zeros_like(rows), np.zeros(rows.shape, int)
        if rows.any():
            a = self.fn(k, *self.feats(rows))
            start[rows], c[rows] = a > 0, np.maximum(a - 1, 0)
        return start, c


# ------------------------------------------------------------------ OPE nuisances, cross-fitted within B
def behaviour(d, act, tr, te):
    """Two-part behaviour model fit on units tr, predicted for units te: logistic P(start | H_k) at every step at
    risk, times multinomial logistic P(class | H_k, start) among starters (the simulator's own factorization)."""
    ii, kk = at_rows(act, tr, lambda x: x >= 0)
    a = act[ii, kk]
    ms = LogisticRegression(C=1.0, max_iter=3000).fit(d.F[ii, kk], (a > 0).astype(int))
    s = a > 0
    mc = LogisticRegression(C=1.0, max_iter=3000).fit(d.F[ii[s], kk[s]], a[s] - 1)
    Xt = d.F[te].reshape(-1, d.F.shape[-1])
    p_start = ms.predict_proba(Xt)[:, 1]
    pc = np.zeros((len(Xt), 5))
    pc[:, mc.classes_] = mc.predict_proba(Xt)
    bp = np.column_stack([1 - p_start, p_start[:, None] * pc])
    return np.maximum(bp.reshape(len(te), K, NACT), 1e-6)


class Nuisance:
    def __init__(self, d, act, B, X, seed):
        """X: dict kind -> features (n, K, p). Behaviour probabilities bp (n, K, 6) and start values Qs[kind]
        (n, K, 5) for B's units, each fold predicted by models fit on the other fold (Qs_f keeps each fold-model's
        predictions on its own training fold too, for the policy-specific wait regressions)."""
        self.d, self.act, self.X = d, act, X
        perm = np.random.default_rng(seed).permutation(B)
        self.folds = [np.sort(perm[: len(B) // 2]), np.sort(perm[len(B) // 2:])]
        n = d.n
        self.bp = np.full((n, K, NACT), 1.0 / NACT)
        self.Qs = {kd: np.zeros((n, K, 5)) for kd in X}
        self.Qs_f = {kd: [None, None] for kd in X}
        for f in (0, 1):
            tr, te = self.folds[1 - f], self.folds[f]
            self.bp[te] = behaviour(d, act, tr, te)
            both = np.concatenate([tr, te])
            for kd, Xk in X.items():
                sm = StartModel("hgb" if kd == "hgb" else "lin", Xk, d, tr)
                q = np.zeros((n, K, 5))
                q[both] = sm.predict(Xk[both].reshape(-1, Xk.shape[-1])).reshape(len(both), K, 5)
                self.Qs_f[kd][f] = q
                self.Qs[kd][te] = q[te]

    def wait_values(self, kd, pi):
        """Policy-specific FQE / ICE of the wait action, backward in k, cross-fitted. pi (n, K, 6)."""
        d, act, Xk = self.d, self.act, self.X[kd]
        Qw = np.zeros((d.n, K))
        for f in (0, 1):
            tr, te = self.folds[1 - f], self.folds[f]
            both = np.concatenate([tr, te])
            Qs, Qw_f = self.Qs_f[kd][f], np.zeros((d.n, K))
            for k in range(K - 1, -1, -1):
                rows = tr[act[tr, k] == 0]
                if k == K - 1:
                    tgt = d.y[rows].astype(float)
                else:
                    Qall = np.concatenate([Qw_f[rows, k + 1, None], Qs[rows, k + 1]], -1)
                    tgt = (pi[rows, k + 1] * Qall).sum(1) * (d.death[rows] > k)
                if len(rows) >= 20 and np.ptp(tgt) > 0:
                    Qw_f[both, k] = np.clip(regressor(kd).fit(Xk[rows, k], tgt).predict(Xk[both, k]), 0, 1)
                else:
                    Qw_f[both, k] = tgt.mean() if len(rows) else 0.0
            Qw[te] = Qw_f[te]
        return Qw


def boot(fun, m, B=NBOOT, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.nanstd([fun(rng.integers(0, m, m)) for _ in range(B)], ddof=1))


def est_pair(fun, y, m):
    """value, se, gain over the clinician (observed mean), se of the gain, by bootstrap."""
    v = fun(np.arange(m))
    return v, boot(fun, m), v - y.mean(), boot(lambda ix: fun(ix) - y[ix].mean(), m)


def conc_rows(out, y, conc, X):
    m = len(y)
    if conc.sum() < 10 or (~conc).sum() < 10:
        return
    out["CONC"] = est_pair(lambda ix: y[ix][conc[ix]].mean() if conc[ix].any() else np.nan, y, m)

    def adj(ix):
        Z = np.column_stack([conc[ix], X[ix]])
        if len(np.unique(y[ix])) < 2:
            return np.nan
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y[ix])
        Z1, Z0 = Z.copy(), Z.copy()
        Z1[:, 0], Z0[:, 0] = 1, 0
        return y[ix].mean() + lr.predict_proba(Z1)[:, 1].mean() - lr.predict_proba(Z0)[:, 1].mean()
    g = adj(np.arange(m))
    out["CONC_ADJ"] = (g, np.nan, g - y.mean(), boot(lambda ix: adj(ix) - y[ix].mean(), m, B=100))


def ope_full(d, act, B, pi, nu, Xadj):
    """pi (n, K, 6): policy probabilities of wait / start A-E at every factual step."""
    m, a, y = len(B), act[B], d.y[B].astype(float)
    at, ac = a >= 0, np.clip(a, 0, NACT - 1)
    p_obs = np.take_along_axis(pi[B], ac[..., None], -1)[..., 0]
    b_obs = np.take_along_axis(nu.bp[B], ac[..., None], -1)[..., 0]
    rho = np.where(at, p_obs / np.maximum(b_obs, B_MIN), 1.0)
    w = np.cumprod(rho, 1)
    w_prev = np.concatenate([np.ones((m, 1)), w[:, :-1]], 1)
    W = w[:, -1]
    T = terminal(d)[B]
    R = np.zeros((m, K))
    R[np.arange(m), T] = y
    out = {"IS": est_pair(lambda ix: (W[ix] * y[ix]).mean(), y, m),
           "WIS": est_pair(lambda ix: (W[ix] * y[ix]).sum() / max(W[ix].sum(), 1e-12), y, m),
           "PDWIS": est_pair(lambda ix: ((w[ix] * R[ix]).sum(0) / np.maximum(w[ix].sum(0), 1e-12)).sum(), y, m)}
    conc_rows(out, y, np.where(at, p_obs > 0, True).all(1), Xadj[B])
    se = lambda v: v.std(ddof=1) / np.sqrt(m)                                  # noqa: E731
    for kd in nu.Qs:
        Qw = nu.wait_values(kd, pi)
        Qall = np.concatenate([Qw[B][..., None], nu.Qs[kd][B]], -1)            # (m, K, 6)
        Vpi = (pi[B] * Qall).sum(-1)
        Qobs = np.take_along_axis(Qall, ac[..., None], -1)[..., 0]
        v0 = Vpi[:, 0]
        out[f"FQE_{kd}"] = (v0.mean(), se(v0), v0.mean() - y.mean(), se(v0 - y))
        phi = np.where(at, w_prev * Vpi - w * Qobs + w * R, 0.0).sum(1)
        out[f"DR_{kd}"] = (phi.mean(), se(phi), phi.mean() - y.mean(), se(phi - y))
        wb, wpb = np.maximum(w.mean(0, keepdims=True), 1e-12), np.maximum(w_prev.mean(0, keepdims=True), 1e-12)
        phw = np.where(at, w_prev / wpb * Vpi - w / wb * (Qobs - R), 0.0).sum(1)
        out[f"WDR_{kd}"] = (phw.mean(), se(phw), phw.mean() - y.mean(), se(phw - y))
    out["_ess"] = W.sum() ** 2 / max((W ** 2).sum(), 1e-12)
    out["_wmean"] = float(W.mean())
    out["_agree"] = float(np.where(at, p_obs > 0, True).all(1).mean())
    return out


def ope_natclass(d, act, B, rec, nu, Xadj):
    """rec (n,): class 0-3 the policy gives at the clinician's start step; weighting only at that step."""
    m, y = len(B), d.y[B].astype(float)
    st = (d.start[B] < K) & (d.cls[B] >= 0)
    S, c, r = np.minimum(d.start[B], K - 1), d.cls[B], rec[B]
    b = nu.bp[B, S]
    pic = b[:, 1:6] / np.maximum(b[:, 1:6].sum(1, keepdims=True), 1e-9)
    pr = np.maximum(pic[np.arange(m), r], B_MIN)
    match = st & (c == r)
    W = np.where(st, match / pr, 1.0)
    out = {"IS": est_pair(lambda ix: (W[ix] * y[ix]).mean(), y, m),
           "WIS": est_pair(lambda ix: (W[ix] * y[ix]).sum() / W[ix].sum(), y, m)}
    conc_rows(out, y, ~st | match, Xadj[B])
    se = lambda v: v.std(ddof=1) / np.sqrt(m)                                  # noqa: E731
    for kd in nu.Qs:
        q = nu.Qs[kd][B, S][np.arange(m), r]
        dm = np.where(st, q, y)
        aipw = np.where(st, q + match / pr * (y - q), y)
        out[f"FQE_{kd}"] = (dm.mean(), se(dm), dm.mean() - y.mean(), se(dm - y))
        out[f"DR_{kd}"] = (aipw.mean(), se(aipw), aipw.mean() - y.mean(), se(aipw - y))
    out["PDWIS"] = out["WIS"]                             # one weighted decision: per-decision = trajectory weighting
    for kd in nu.Qs:
        out[f"WDR_{kd}"] = out[f"DR_{kd}"]                    # single-step AIPW (no per-step normalization to apply)
    out["_ess"] = W.sum() ** 2 / (W ** 2).sum()
    out["_wmean"] = float(W.mean())
    out["_agree"] = float((~st | match).mean())
    return out


def pi_onehot(pa):
    return np.eye(NACT)[pa]


def pi_deadline(bp, s=2):
    pi = bp.copy()
    p = pi[:, s].copy()
    pi[:, s, 1] = p[:, 0] + p[:, 1]
    pi[:, s, 0] = 0.0
    return pi


# ------------------------------------------------------------------ one replicate
def replicate(scen, draw, nsub=None, R=8, world=None, log=print):
    import time
    t0 = time.time()
    w, g, gc = world if world is not None else sp.make_world(scen)
    d = sp.Data(scen, draw)
    act = actions(d)
    rng = np.random.default_rng(100 + draw)
    pool = np.arange(d.n) if nsub is None else np.sort(rng.choice(d.n, nsub, replace=False))
    perm = rng.permutation(pool)
    A, B = np.sort(perm[: len(pool) // 2]), np.sort(perm[len(pool) // 2:])
    enc = fit_encoder(d, A, act, seed=draw)
    E, Bnet, Qnet = encode(enc, d.pre, d.F)
    Phi_deep, Phi_lin = np.concatenate([E, d.F], -1), d.F
    sm_deep = StartModel("lin", Phi_deep, d, A)
    hd = {"fqi_deep": fqi(Phi_deep, act, d, A, seed=draw), "fqi_cql": fqi(Phi_deep, act, d, A, cql=CQL_ALPHA, seed=draw),
          "fqi_lin": fqi(Phi_lin, act, d, A, seed=draw), "sm_deep": sm_deep,
          "ice0": ice_regimes(Phi_deep, act, d, A, sm_deep)}
    stA = A[(d.start[A] < K) & (d.cls[A] >= 0)]
    hd["best_single"] = int(Qnet[stA, np.minimum(d.start[stA], K - 1), :4].mean(0).argmax())
    pols = make_policies(hd)
    log(f"   [{scen} {draw} n={len(pool)}] learned policies ({time.time() - t0:.0f}s)")
    nu = Nuisance(d, act, B, {"lin": Phi_lin, "hgb": Phi_lin, "deep": Phi_deep}, seed=draw)
    Xadj = np.concatenate([d.F[:, 0], d.pre[:, -1]], 1)
    nzR = w.run(np.random.default_rng(7000 + draw), start=K, rep=R)[1]

    def truth(pol):
        pol.reset(R, w.n)
        r, _ = w.run(nzR, gamma=g, gamma_c=gc, policy=pol)
        return float(r["p30"][:, B].mean())

    v_clin = truth(sp.Policy(d))
    rows = []
    y = d.y[B].astype(float)
    se_y = y.std(ddof=1) / np.sqrt(len(y))
    rows += pack(scen, draw, len(pool), "clinician", v_clin, v_clin,
                 {e: (y.mean(), se_y, 0.0, 0.0) for e in ("IS", "WIS", "PDWIS", "CONC", "CONC_ADJ")
                  + tuple(f"{x}_{kd}" for x in ("FQE", "DR", "WDR") for kd in NUIS)} | {"_ess": len(y), "_wmean": 1.0, "_agree": 1.0})
    for nm, (kind, fn) in pols.items():
        lin = nm == "fqi_lin"
        Phi = Phi_lin if lin else Phi_deep
        tv = truth(SimPol(d, enc, kind, fn, lin, nm))
        if kind == "regime":
            s, c = fn(Phi[:, 0], Bnet[:, 0], Qnet[:, 0])
            pa = np.where(np.arange(K)[None, :] == s[:, None], 1 + c[:, None], 0)
            res = ope_full(d, act, B, pi_onehot(pa), nu, Xadj)
        elif kind == "full":
            pa = fn(None, Phi.reshape(-1, Phi.shape[-1]), Bnet.reshape(-1, NACT), Qnet.reshape(-1, 5)).reshape(d.n, K)
            res = ope_full(d, act, B, pi_onehot(pa), nu, Xadj)
        else:
            S = np.minimum(d.start, K - 1)
            ix = np.arange(d.n)
            rec = fn(None, Phi[ix, S], Bnet[ix, S], Qnet[ix, S])
            res = ope_natclass(d, act, B, rec, nu, Xadj)
        rows += pack(scen, draw, len(pool), nm, tv, v_clin, res)
        log(f"   [{scen} {draw} n={len(pool)}] {nm}: true gain {100 * (tv - v_clin):+.2f} ({time.time() - t0:.0f}s)")
    tv = truth(sp.Forced(d, 0, 0))
    pa = np.where(np.arange(K)[None, :] == 0, 1, 0) * np.ones((d.n, 1), int)
    rows += pack(scen, draw, len(pool), "forced_s0_A", tv, v_clin, ope_full(d, act, B, pi_onehot(pa), nu, Xadj))
    tv = truth(sp.Deadline(d, 2, 0))
    rows += pack(scen, draw, len(pool), "deadline_6h_A", tv, v_clin, ope_full(d, act, B, pi_deadline(nu.bp), nu, Xadj))
    log(f"   [{scen} {draw} n={len(pool)}] done ({time.time() - t0:.0f}s)")
    return rows


def pack(scen, draw, n, nm, tv, v_clin, res):
    out = []
    for est, v in res.items():
        if est.startswith("_"):
            continue
        val, se, g, seg = v
        out.append(dict(scenario=scen, draw=draw, n=n, policy=nm, kind=KIND[nm], estimator=est, est=val, se=se,
                        est_gain=g, se_gain=seg, truth=tv, true_gain=tv - v_clin, ess=res.get("_ess"),
                        wmean=res.get("_wmean"), agree=res.get("_agree")))
    return out
