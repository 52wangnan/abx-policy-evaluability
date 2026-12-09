"""Estimators of start-time regime values theta(s) = P(alive at 30 d under g_s).

g_s: "start antibiotics at step s if alive and untreated" (s = 0..K-1), s = K: never in the window.
Observed per unit: start step (K = not started in window), death step (k = died within step k after
the decision at k; K+1 = alive through the window), surv30, and the history features F[:, k, :]
built only from information recorded up to the decision at step k.

Estimators (all cross-fitted over folds):
  naive   unweighted mean outcome among followers of g_s
  ipw     clone-censor-weight with the exact start step, Hajek-normalized
  dr      sequential doubly robust (iterated conditional expectations + EIF correction)
Nuisances: pooled ridge-logistic start hazard; per-(s, k) ridge fractional-logistic ICE regressions.
"""
import os
from pathlib import Path

import numpy as np

SIM = Path(os.environ.get("MIMIC_WORK_DIR", Path.home() / "mimic")) / "derived" / "timing" / "semisynth"
K, PRE = 16, 8
CONTRASTS = [(0, K), (0, 8)]                                     # start now vs never; now vs 24 h
REAL_WINDOW = ["sofa24", "cardio", "resp", "renal", "hr", "mbp_min", "rr", "temp_max", "spo2_min", "lactate",
               "wbc", "creatinine", "ne_dose", "invasive_vent"]


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def logit_fit(X, y, lam=1.0, iters=30):
    """Ridge logistic regression (intercept in column 0, unpenalized); y may be fractional."""
    d = X.shape[1]
    beta = np.zeros(d)
    pen = np.full(d, lam)
    pen[0] = 0.0
    for _ in range(iters):
        p = sig(X @ beta)
        W = p * (1 - p)
        g = X.T @ (y - p) - pen * beta
        H = (X * W[:, None]).T @ X + np.diag(pen) + 1e-6 * np.eye(d)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return beta


def load(name, draw):
    ctx = np.load(SIM / "context.npz")
    z = np.load(SIM / f"{name}.npz")
    feats = list(ctx["feats"])
    X = ctx["X"].astype(float)                                  # (n, PRE+K, f) real, forward-filled
    n = X.shape[0]
    Y, meas = z["Y"][draw].astype(float), z["meas"][draw].astype(bool)   # use Y only where measured
    y_last = np.empty((n, K))
    since = np.zeros((n, K))
    cur = np.full(n, np.nan)
    last_k = np.zeros(n)
    for k in range(K):
        cur = np.where(meas[:, k], Y[:, k], cur)
        last_k = np.where(meas[:, k], k, last_k)
        y_last[:, k] = cur
        since[:, k] = k - last_k
    dy = np.diff(y_last, axis=1, prepend=y_last[:, :1])
    cols = []
    base = [ctx["age"], ctx["female"], ctx["charlson"], X[:, PRE - 1, feats.index("sofa24")],
            X[:, :PRE, feats.index("sofa24")].max(1), (X[:, PRE - 1, feats.index("ne_dose")] > 0),
            X[:, PRE - 1, feats.index("invasive_vent")]]
    for b in base:
        cols.append(np.repeat(np.asarray(b, float)[:, None], K, 1))
    for f in REAL_WINDOW:
        a = X[:, PRE:, feats.index(f)]
        cols.append((a > 0).astype(float) if f == "ne_dose" else a)
    masks = ctx["M"][:, PRE:, list(ctx["masked"]).index("lactate")].astype(float)
    cols += [masks, y_last, dy, meas.astype(float), since, ctx["culture_known"].astype(float),
             np.repeat((np.arange(K) / K)[None, :], n, 0)]
    F = np.stack(cols, -1)                                       # (n, K, d)
    mu = F.reshape(-1, F.shape[-1]).mean(0)
    sd = F.reshape(-1, F.shape[-1]).std(0) + 1e-9
    F = (F - mu) / sd
    F = np.concatenate([np.ones((n, K, 1)), F], -1)              # intercept
    return dict(F=F, start=z["start"][draw].astype(int), death=z["death"][draw].astype(int),
                y=z["surv30"][draw].astype(float), truth=z["truth_surv30"].mean(0), truth_ind=z["truth_surv30"])


def hazard_model(F, start, death, idx, lam=1.0):
    """Pooled start hazard over person-steps at risk (untreated before k, alive at k)."""
    rows, ys = [], []
    for k in range(K):
        r = idx[(start[idx] >= k) & (death[idx] >= k)]
        rows.append(F[r, k])
        ys.append((start[r] == k).astype(float))
    return logit_fit(np.concatenate(rows), np.concatenate(ys), lam)


def follow_prob(F, beta, s):
    """Pi_{j <= min(s, k)} P(A_j = g_s(j) | H_j), as an (n, K) array of cumulative probabilities per step k."""
    lam = sig(F @ beta)                                          # (n, K) start hazard at each step
    p = np.where(np.arange(K)[None, :] < s, 1 - lam, np.where(np.arange(K)[None, :] == s, lam, 1.0))
    return np.cumprod(p, axis=1)


def consistent(start, s, k):
    """Unit's treatment history agrees with g_s through the decision at step k."""
    return (start > k) if k < s else (start == s)


def ice_dr(d, s, tr, te, beta, lam=1.0):
    """Sequential DR for regime s: fit ICE on tr, return EIF values on te (and IPW/naive pieces)."""
    F, start, death, y = d["F"], d["start"], d["death"], d["y"]
    n = len(y)
    Q = np.zeros((n, K + 1))                                     # Q[:, k] = Q_k(H_k), Q[:, K] = outcome
    Q[:, K] = y
    for k in range(K - 1, -1, -1):
        alive_next = death > k
        target = np.where(alive_next, Q[:, k + 1], 0.0)         # died within step k -> 0
        fit_set = tr[consistent(start[tr], s, k) & (death[tr] >= k)]
        if len(fit_set) < 30 or np.ptp(target[fit_set]) == 0:
            Q[:, k] = target[fit_set].mean() if len(fit_set) else 0.0
            continue
        b = logit_fit(F[fit_set, k], target[fit_set], lam)
        Q[:, k] = sig(F[:, k] @ b)
    cum = np.clip(follow_prob(F, beta, s), 1e-3, None)          # (n, K) cumulative follow prob through step k
    phi = Q[:, 0].copy()
    for k in range(K):
        C = (consistent(start, s, k) & (death >= k)) / cum[:, k]
        nxt = np.where(death > k, Q[:, k + 1], 0.0)
        phi += C * (nxt - Q[:, k])
    # IPW pieces: followers through the end; weight = 1 / cum prob at the last decision taken
    if s < K:
        foll = (start == s) | ((death < s) & (start > death))
        last = np.where(start == s, s, np.minimum(death, K - 1))
    else:
        foll = start == K
        last = np.minimum(death, K - 1)
    w = foll / cum[np.arange(n), last]
    return phi[te], w[te], foll[te]


def estimate(d, folds=5, seed=0, lam=1.0):
    n = len(d["y"])
    fold = np.random.default_rng(seed).permutation(n) % folds
    out = {m: np.zeros((K + 1, 2)) for m in ("naive", "ipw", "dr")}
    phis = {s: np.zeros(n) for s in range(K + 1)}
    ws = {s: np.zeros(n) for s in range(K + 1)}
    fl = {s: np.zeros(n, bool) for s in range(K + 1)}
    for f in range(folds):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        beta = hazard_model(d["F"], d["start"], d["death"], tr, lam)
        for s in range(K + 1):
            phi, w, foll = ice_dr(d, s, tr, te, beta, lam)
            phis[s][te], ws[s][te], fl[s][te] = phi, w, foll
    y = d["y"]
    infl = {"dr": {}, "ipw": {}}
    for s in range(K + 1):
        phi = phis[s]
        out["dr"][s] = phi.mean(), phi.std(ddof=1) / np.sqrt(n)
        infl["dr"][s] = phi - phi.mean()
        w = ws[s]
        th = (w * y).sum() / w.sum()
        infl["ipw"][s] = w * (y - th) / w.mean()
        out["ipw"][s] = th, infl["ipw"][s].std(ddof=1) / np.sqrt(n)
        f_ = fl[s]
        m = y[f_].mean() if f_.any() else np.nan
        out["naive"][s] = m, (y[f_].std(ddof=1) / np.sqrt(f_.sum()) if f_.sum() > 1 else np.nan)
    contrasts = {}
    for a, b in CONTRASTS:
        for m in ("dr", "ipw"):
            contrasts[(m, a, b)] = (out[m][a, 0] - out[m][b, 0],
                                    (infl[m][a] - infl[m][b]).std(ddof=1) / np.sqrt(n))
        contrasts[("naive", a, b)] = (out["naive"][a, 0] - out["naive"][b, 0],
                                      np.hypot(out["naive"][a, 1], out["naive"][b, 1]))
    return out, contrasts
