"""Clinician-in-the-loop class recommendation at the natural start time (plan section 10).

Framework: one deep sequence network encodes the pre-t0 trajectory (24 h) and the post-t0 panel up to the step at
which the clinician starts antibiotics; nuisance heads give the class propensity pi(a | H_S) and the post-start
outcome Q+(H_S, a); cross-fitted doubly robust scores Gamma_i(a) turn every starter into a full vector of debiased
class values; a policy head on the shared representation is trained to maximise the debiased value of
"start when the clinician does, with the recommended class", restricted to supported classes (pi >= TAU).
Baselines: clinician, best single class, plug-in argmax Q (logit, HGB, network), support-constrained plug-in
(BCQ-style), DR-learner (HGB), multi-output DR tree, linear DR policy. Truth: P[i, a] from semisynth_het.py.
Arrays stay in memory; outputs are aggregate.
"""
import copy
import os

import numpy as np
import torch
from torch import nn

from semisynth_timing import PRE, SIM, K

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
NA, NC = 4, 5
TAU, PI_MIN = 0.05, 0.01
REAL_WINDOW = ["sofa24", "cardio", "resp", "renal", "hr", "mbp_min", "rr", "temp_max", "spo2_min", "lactate",
               "wbc", "creatinine", "ne_dose", "invasive_vent"]
NET = dict(hid=64, drop=0.1, lr=2e-3, wd=1e-4, bs=256, epochs=60, patience=6, val=0.15)


# ------------------------------------------------------------------ data
def real_parts(ctx):
    """Real (non-simulated) columns of the analysis features: base (7) + REAL_WINDOW (14); lactate mask; culture."""
    feats = list(ctx["feats"])
    X = ctx["X"].astype(float)
    base = [ctx["age"], ctx["female"], ctx["charlson"], X[:, PRE - 1, feats.index("sofa24")],
            X[:, :PRE, feats.index("sofa24")].max(1), (X[:, PRE - 1, feats.index("ne_dose")] > 0),
            X[:, PRE - 1, feats.index("invasive_vent")]]
    cols = [np.repeat(np.asarray(b, float)[:, None], K, 1) for b in base]
    for f in REAL_WINDOW:
        a = X[:, PRE:, feats.index(f)]
        cols.append((a > 0).astype(float) if f == "ne_dose" else a)
    lacm = ctx["M"][:, PRE:, list(ctx["masked"]).index("lactate")].astype(float)
    return np.stack(cols, -1), lacm, ctx["culture_known"].astype(float)


def raw_stack(ctx, Y, meas):
    """Unstandardized analysis features (n, K, 28) for one simulated draw (Y, meas)."""
    n = Y.shape[0]
    y_last, since = np.empty((n, K)), np.zeros((n, K))
    cur, last_k = np.full(n, np.nan), np.zeros(n)
    for k in range(K):
        cur = np.where(meas[:, k], Y[:, k], cur)
        last_k = np.where(meas[:, k], k, last_k)
        y_last[:, k], since[:, k] = cur, k - last_k
    dy = np.diff(y_last, axis=1, prepend=y_last[:, :1])
    R, lacm, cul = real_parts(ctx)
    return np.concatenate([R, np.stack([lacm, y_last, dy, meas.astype(float), since, cul,
                                        np.repeat((np.arange(K) / K)[None, :], n, 0)], -1)], -1)


def load_het(name, draw):
    ctx = np.load(SIM / "context.npz")
    z = np.load(SIM / f"{name}.npz")
    feats = list(ctx["feats"])
    X = ctx["X"].astype(float)
    n = X.shape[0]
    Y, meas = z["Y"][draw].astype(float), z["meas"][draw].astype(bool)
    y_last, since = np.empty((n, K)), np.zeros((n, K))
    cur, last_k = np.full(n, np.nan), np.zeros(n)
    for k in range(K):
        cur = np.where(meas[:, k], Y[:, k], cur)
        last_k = np.where(meas[:, k], k, last_k)
        y_last[:, k], since[:, k] = cur, k - last_k
    dy = np.diff(y_last, axis=1, prepend=y_last[:, :1])
    base = [ctx["age"], ctx["female"], ctx["charlson"], X[:, PRE - 1, feats.index("sofa24")],
            X[:, :PRE, feats.index("sofa24")].max(1), (X[:, PRE - 1, feats.index("ne_dose")] > 0),
            X[:, PRE - 1, feats.index("invasive_vent")]]
    cols = [np.repeat(np.asarray(b, float)[:, None], K, 1) for b in base]
    for f in REAL_WINDOW:
        a = X[:, PRE:, feats.index(f)]
        cols.append((a > 0).astype(float) if f == "ne_dose" else a)
    masks = ctx["M"][:, PRE:, list(ctx["masked"]).index("lactate")].astype(float)
    cols += [masks, y_last, dy, meas.astype(float), since, ctx["culture_known"].astype(float),
             np.repeat((np.arange(K) / K)[None, :], n, 0)]
    F = std(np.stack(cols, -1))
    pre = std(np.concatenate([X[:, :PRE], ctx["M"][:, :PRE].astype(float)], -1))     # (n, PRE, 23)
    raw_pre = X[:, :PRE]
    summ = np.concatenate([raw_pre[:, -1], raw_pre.min(1), raw_pre.max(1), raw_pre.mean(1),
                           raw_pre[:, -1] - raw_pre[:, 0], ctx["M"][:, :PRE].mean(1)], 1)
    start = z["start"][draw].astype(int)
    st = start < K
    Fs = F[np.arange(n), np.minimum(start, K - 1)]                                   # features at the start step
    Xs = std(np.concatenate([Fs, summ], 1))
    return dict(F=F, pre=pre, Xs=Xs, start=start, starter=st, cls=z["cls"][draw].astype(int),
                y=z["surv30"][draw].astype(float), P=z["P"][draw].astype(float))


def std(a):
    flat = a.reshape(-1, a.shape[-1])
    return (a - flat.mean(0)) / (flat.std(0) + 1e-9)


def folds_of(n, k=5, seed=0):
    return np.random.default_rng(seed).permutation(n) % k


# ------------------------------------------------------------------ classical nuisances and DR scores
def classic_nuisance(Xs, A, Y, fold, kind):
    """Out-of-fold pi (m, NC) and Q+ (m, NC) among starters."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    def clf():
        return (LogisticRegression(C=0.5, max_iter=3000) if kind == "logit" else
                HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40))
    m = len(A)
    pi, Q = np.zeros((m, NC)), np.zeros((m, NC))
    for j in np.unique(fold):
        tr, te = fold != j, fold == j
        c = clf().fit(Xs[tr], A[tr])
        pi[np.ix_(te, c.classes_)] = c.predict_proba(Xs[te])
        for a in range(NC):
            idx = tr & (A == a)
            Q[te, a] = Y[idx].mean() if np.ptp(Y[idx]) == 0 else clf().fit(Xs[idx], Y[idx]).predict_proba(Xs[te])[:, 1]
    return pi, Q


def dr_scores(pi, Q, A, Y):
    G = Q[:, :NA].copy()
    for a in range(NA):
        G[:, a] += (A == a) / np.maximum(pi[:, a], PI_MIN) * (Y - Q[:, a])
    return G


# ------------------------------------------------------------------ network
class NatPolNet(nn.Module):
    def __init__(self, d_pre, d_post, hid=64, drop=0.1):
        super().__init__()
        self.pre_in = nn.Sequential(nn.Linear(d_pre, hid), nn.ELU())
        self.pre_gru = nn.GRU(hid, hid, batch_first=True)
        self.post_in = nn.Sequential(nn.Linear(d_post, hid), nn.ELU())
        self.post_gru = nn.GRU(hid, hid, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(2 * hid, hid), nn.ELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.ELU())
        self.pi, self.q = nn.Linear(hid, NC), nn.Linear(hid, NC)

    def encode(self, pre, post, S):
        _, hp = self.pre_gru(self.pre_in(pre))                   # pre-t0 trajectory -> initial state
        zp = self.post_in(post)
        out, _ = self.post_gru(zp, hp)                           # causal: output at S uses steps <= S only
        b = torch.arange(len(S))
        return self.trunk(torch.cat([out[b, S], zp[b, S]], -1))

    def forward(self, pre, post, S):
        h = self.encode(pre, post, S)
        return h, self.pi(h), self.q(h)


def tens(d, idx):
    return (torch.tensor(d["pre"][idx], dtype=torch.float32), torch.tensor(d["F"][idx], dtype=torch.float32),
            torch.tensor(np.minimum(d["start"][idx], K - 1)))


def fit_net(d, units, A, Y, seed, cql=0.0, p=NET):
    """Train encoder + nuisance heads on starters `units` (indices into d) with class A and outcome Y."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(units))
    nv = int(len(units) * p["val"])
    va, fi = perm[:nv], perm[nv:]
    net = NatPolNet(d["pre"].shape[-1], d["F"].shape[-1], p["hid"], p["drop"])
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["wd"])
    pre, post, S = tens(d, units)
    At, Yt = torch.tensor(A), torch.tensor(Y, dtype=torch.float32)

    def loss(ix):
        _, lp, lq = net(pre[ix], post[ix], S[ix])
        l_ = nn.functional.cross_entropy(lp, At[ix]) + \
            nn.functional.binary_cross_entropy_with_logits(lq[torch.arange(len(ix)), At[ix]], Yt[ix])
        if cql:
            obs = At[ix] < NA
            if obs.any():
                l_ = l_ + cql * (torch.logsumexp(lq[obs, :NA], -1) - lq[obs, At[ix][obs]]).mean()
        return l_

    best, state, bad = np.inf, None, 0
    vix = torch.tensor(va)
    for _ in range(p["epochs"]):
        net.train()
        o = rng.permutation(fi)
        for b in range(0, len(o), p["bs"]):
            opt.zero_grad()
            loss(torch.tensor(o[b:b + p["bs"]])).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss(vix).item()
        if v < best - 1e-5:
            best, state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    net.load_state_dict(state)
    net.eval()
    return net


def net_predict(net, d, idx):
    pre, post, S = tens(d, idx)
    with torch.no_grad():
        h, lp, lq = net(pre, post, S)
    return h.numpy(), torch.softmax(lp, -1).numpy(), torch.sigmoid(lq).numpy()


# ------------------------------------------------------------------ policy learners on DR scores
def masked_softmax_policy(Z, G, pi, val_frac=0.2, l2=1e-3, epochs=400, seed=0, hidden=0):
    """Train a (linear or one-hidden-layer) softmax policy on features Z to maximise mean sum_a p_a(Z) Gc_a,
    classes with pi < TAU masked. Returns a predict(Z_new, pi_new) function."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = len(G)
    perm = rng.permutation(m)
    nv = int(m * val_frac)
    va, fi = perm[:nv], perm[nv:]
    Gc = G - G.mean(1, keepdims=True)
    Zt, Gt = torch.tensor(Z, dtype=torch.float32), torch.tensor(Gc, dtype=torch.float32)
    Mt = torch.tensor(pi[:, :NA] >= TAU)
    f = (nn.Linear(Z.shape[1], NA) if not hidden else
         nn.Sequential(nn.Linear(Z.shape[1], hidden), nn.ELU(), nn.Linear(hidden, NA)))
    opt = torch.optim.Adam(f.parameters(), lr=1e-2, weight_decay=l2)

    def val(ix):
        lg = f(Zt[ix]).masked_fill(~Mt[ix], -1e9)
        return -(torch.softmax(lg, -1) * Gt[ix]).sum(-1).mean()

    best, state, bad = np.inf, None, 0
    vi, ti = torch.tensor(va), torch.tensor(fi)
    for _ in range(epochs):
        opt.zero_grad()
        val(ti).backward()
        opt.step()
        with torch.no_grad():
            v = val(vi).item()
        if v < best - 1e-6:
            best, state, bad = v, copy.deepcopy(f.state_dict()), 0
        else:
            bad += 1
            if bad >= 30:
                break
    f.load_state_dict(state)

    def predict(Zn, pin):
        with torch.no_grad():
            lg = f(torch.tensor(Zn, dtype=torch.float32)).masked_fill(~torch.tensor(pin[:, :NA] >= TAU), -1e9)
        return lg.argmax(-1).numpy()
    return predict


def support_argmax(V, pi):
    return np.where(pi[:, :NA] >= TAU, V, -np.inf).argmax(1)


def dr_tree(Xtr, Gtr, pitr, Xte, pite):
    from sklearn.tree import DecisionTreeRegressor
    t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=150).fit(Xtr, Gtr)
    return support_argmax(t.predict(Xte), pite)


def dr_learner(Xtr, Gtr, Xte, pite):
    from sklearn.ensemble import HistGradientBoostingRegressor
    V = np.column_stack([HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                                       min_samples_leaf=40).fit(Xtr, Gtr[:, a]).predict(Xte)
                         for a in range(NA)])
    return support_argmax(V, pite)


# ------------------------------------------------------------------ one benchmark replicate
def run_draw(d, seed=0, nets=True):
    """Returns {policy: recommended class for every starter (array over starters)}, starter index, DR scores."""
    st = np.where(d["starter"])[0]
    A, Y = d["cls"][st], d["y"][st]
    Xs = d["Xs"][st]
    fold = folds_of(len(st), 5, seed)
    out, extra = {}, {}
    pis, Gs = {}, {}
    for kind in ("logit", "hgb"):
        pi, Q = classic_nuisance(Xs, A, Y, fold, kind)
        pis[kind], Gs[kind] = pi, dr_scores(pi, Q, A, Y)
        out[f"plugin_{kind}"] = support_argmax(Q[:, :NA], np.ones_like(pi))
        out[f"supp_{kind}"] = support_argmax(Q[:, :NA], pi)
    if nets:
        H = np.zeros((len(st), NET["hid"]))
        pin, Qn, Qc = np.zeros((len(st), NC)), np.zeros((len(st), NC)), np.zeros((len(st), NC))
        for j in range(5):
            tr, te = fold != j, fold == j
            net = fit_net(d, st[tr], A[tr], Y[tr], seed * 10 + j)
            H[te], pin[te], Qn[te] = net_predict(net, d, st[te])
            netc = fit_net(d, st[tr], A[tr], Y[tr], seed * 10 + j, cql=1.0)
            Qc[te] = net_predict(netc, d, st[te])[2]
        pis["net"], Gs["net"] = pin, dr_scores(pin, Qn, A, Y)
        out["plugin_net"] = Qn[:, :NA].argmax(1)
        out["natpol_q"] = support_argmax(Qn[:, :NA], pin)              # main: deep Q restricted to supported classes
        Gs["net_clip"] = dr_scores(np.maximum(pin, 0.05), Qn, A, Y)
        ratio = pin[:, :NA] / pin[:, :NA].max(1, keepdims=True)
        out["bcq_net"] = np.where(ratio >= 0.3, Qn[:, :NA], -np.inf).argmax(1)
        out["cql_net"] = Qc[:, :NA].argmax(1)
    # policies trained on DR scores, cross-fitted over the same folds
    names = ["best_single", "drlin_hgb", "drtree_hgb", "drlearner_hgb"] + \
            (["natpol_dr", "natpol_dr_mlp", "natpol_dr_clip", "natpol_dr_hgbscores"] if nets else [])
    for nm in names:
        out[nm] = np.zeros(len(st), int)
    for j in range(5):
        tr, te = fold != j, fold == j
        Gh, ph = Gs["hgb"], pis["hgb"]
        out["best_single"][te] = int(np.argmax(Gh[tr].mean(0)))
        out["drlin_hgb"][te] = masked_softmax_policy(Xs[tr], Gh[tr], ph[tr], seed=seed + j)(Xs[te], ph[te])
        out["drtree_hgb"][te] = dr_tree(Xs[tr], Gh[tr], ph[tr], Xs[te], ph[te])
        out["drlearner_hgb"][te] = dr_learner(Xs[tr], Gh[tr], Xs[te], ph[te])
        if nets:
            Gn, pn = Gs["net"], pis["net"]
            Z = np.concatenate([H, Xs], 1)                       # shared representation + current features
            out["natpol_dr"][te] = masked_softmax_policy(Z[tr], Gn[tr], pn[tr], seed=seed + j)(Z[te], pn[te])
            out["natpol_dr_mlp"][te] = masked_softmax_policy(Z[tr], Gn[tr], pn[tr], seed=seed + j, hidden=32)(Z[te], pn[te])
            Gcl = Gs["net_clip"]
            out["natpol_dr_clip"][te] = masked_softmax_policy(Z[tr], Gcl[tr], pn[tr], seed=seed + j)(Z[te], pn[te])
            out["natpol_dr_hgbscores"][te] = masked_softmax_policy(Z[tr], Gh[tr], ph[tr], seed=seed + j)(Z[te], ph[te])
    extra.update(st=st, A=A, Y=Y, G=Gs, pi=pis)
    return out, extra


def evaluate(d, out, extra):
    """True value (mean over all units of P[i, d_i]), DR-estimated gain over the clinician, support share."""
    P, st, A, Y = d["P"], extra["st"], extra["A"], extra["Y"]
    n = len(P)
    nonst = ~d["starter"]
    v_nonst = P[nonst, 0].sum()
    v_clin = (P[st, NA].sum() + v_nonst) / n
    best = P[st, :NA].argmax(1)
    v_or = (P[st, best].sum() + v_nonst) / n
    rows = [dict(policy="clinician", value=v_clin, gain=0.0, regret=v_or - v_clin, est_gain=0.0, se_gain=0.0,
                 support=1.0, share=np.bincount(np.clip(A, 0, NA), minlength=NC)[:NA] / len(A)),
            dict(policy="oracle_latent", value=v_or, gain=v_or - v_clin, regret=0.0, est_gain=np.nan, se_gain=np.nan,
                 support=np.nan, share=np.bincount(best, minlength=NA) / len(best))]
    Gref, piref = extra["G"]["hgb"], extra["pi"]["hgb"]
    for nm, rec in out.items():
        v = (P[st, rec].sum() + v_nonst) / n
        phi = Gref[np.arange(len(st)), rec] - Y                  # DR gain over the clinician among starters
        rows.append(dict(policy=nm, value=v, gain=v - v_clin, regret=v_or - v, est_gain=phi.sum() / n,
                         se_gain=phi.std(ddof=1) * np.sqrt(len(st)) / n,
                         support=(piref[np.arange(len(st)), rec] >= TAU).mean(),
                         share=np.bincount(rec, minlength=NA) / len(rec)))
    return rows
