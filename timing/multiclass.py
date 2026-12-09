"""Estimators for joint start-time x regimen-class regimes (新方向_多元_分析计划.md, sections 2 and 4).

Regimes r = (s, a): start class a at step s if alive and untreated (s = 0..K-1, a = 0..3 for A-D), index s*NA+a;
never (index K*NA). Natural-timing class switches d_a are handled separately (no start-hazard model needed).

Data dict d: F (n, K, p) history features with intercept in column 0; start (n,) start step (K = not started);
cls (n,) observed initial class 0..4 (A-E; -1 if not started); death (n,) death step (K+1 = alive through the
window); y (n,) 30-day survival.

Nuisances (cross-fitted): pooled start hazard h_k; multinomial class model pi_c(H_s) on starters; post-start
outcome Q+(H_s, a) = E[Y | start at s with class a, H_s] (usual care after the start, so no post-start steps);
pre-start ICE M_k^{s,a} pooled over pending start steps within each class.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from estimators import K, hazard_model, logit_fit, sig

NA, NC = 4, 5
CLS = "ABCDE"
R = K * NA + 1
NEVER = K * NA
WINDOWS = {"0-6h": [0, 1], "6-24h": list(range(2, 8)), "24-48h": list(range(8, 16))}
WINDOWS5 = {"0-3h": [0], "3-6h": [1], "6-12h": [2, 3], "12-24h": list(range(4, 8)), "24-48h": list(range(8, 16))}
HGB = dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
           early_stopping=False)
PI_MIN, DEN_MIN = 0.01, 1e-3


def regime(r):
    return (K, -1) if r == NEVER else divmod(r, NA)


# ------------------------------------------------------------------ nuisance learners
class Reg:
    """Fractional outcome regression: ridge logistic ('logit') or gradient-boosted trees ('hgb')."""

    def __init__(self, kind, lam=1.0, seed=0):
        self.kind, self.lam, self.seed = kind, lam, seed

    def fit(self, X, y):
        self.const = float(y.mean()) if len(y) < 30 or np.ptp(y) == 0 else None
        if self.const is None:
            if self.kind == "logit":
                self.b = logit_fit(X, y, self.lam)
            else:
                self.m = HistGradientBoostingRegressor(random_state=self.seed, **HGB).fit(X[:, 1:], y)
        return self

    def predict(self, X):
        if self.const is not None:
            return np.full(len(X), self.const)
        if self.kind == "logit":
            return sig(X @ self.b)
        return np.clip(self.m.predict(X[:, 1:]), 0.0, 1.0)


def onehot(c, m):
    o = np.zeros((m, NC))
    o[np.arange(m), c] = 1.0
    return o


def class_model(F, start, cls, death, idx, kind="logit", seed=0):
    st = idx[(start[idx] < K) & (cls[idx] >= 0)]
    X = np.c_[F[st, start[st]][:, 1:], start[st] / K]
    if kind == "logit":
        m = LogisticRegression(C=1.0, max_iter=3000).fit(X, cls[st])
    else:
        m = HistGradientBoostingClassifier(random_state=seed, max_iter=150, learning_rate=0.1, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0, early_stopping=False).fit(X, cls[st])
    return m


def class_prob(m, F):
    n = F.shape[0]
    X = np.concatenate([F[:, :, 1:], np.broadcast_to((np.arange(K) / K)[None, :, None], (n, K, 1))], -1)
    P = np.zeros((n * K, NC))
    P[:, m.classes_] = m.predict_proba(X.reshape(n * K, -1))
    return P.reshape(n, K, NC)


def qplus_design(Fk, k, c, kind):
    m = len(Fk)
    oh = onehot(np.broadcast_to(c, (m,)), m)
    kk = np.full((m, 1), k / K) if np.isscalar(k) else (np.asarray(k)[:, None] / K)
    if kind == "logit":
        inter = (Fk[:, 1:, None] * oh[:, None, :]).reshape(m, -1)
        return np.concatenate([Fk, oh[:, 1:], kk, inter], 1)
    return np.concatenate([Fk, kk, oh], 1)


def fit_qplus(F, start, cls, death, y, idx, kind, seed=0):
    st = idx[(start[idx] < K) & (cls[idx] >= 0)]
    X = qplus_design(F[st, start[st]], start[st], cls[st], kind)
    L = Reg(kind, lam=2.0, seed=seed).fit(X, y[st])
    n = F.shape[0]
    Qp = np.zeros((NA, n, K))
    for a in range(NA):
        for k in range(K):
            Qp[a, :, k] = L.predict(qplus_design(F[:, k], k, a, kind))
    return Qp


def pre_design(Fk, gap, kind):
    """Pending regimes of one class at step k, gap = s - k >= 1."""
    m = len(Fk)
    g = np.full((m, 1), gap / K)
    if kind == "logit":
        return np.concatenate([Fk, g, g ** 2, Fk[:, 1:] * g], 1)
    return np.concatenate([Fk, g], 1)


def fit_family(d, tr, kind="logit", seed=0):
    """Qp (NA, n, K), M (R, n, K) pre-start ICE values, Mnat (NA, n, K) for the natural-timing switches."""
    F, start, cls, death, y = d["F"], d["start"], d["cls"], d["death"], d["y"]
    n = len(y)
    Qp = fit_qplus(F, start, cls, death, y, tr, kind, seed)
    M = np.zeros((R, n, K), np.float32)
    Mnat = np.zeros((NA, n, K), np.float32)
    for k in range(K - 1, -1, -1):
        fs = tr[(start[tr] > k) & (death[tr] >= k)]                  # untreated through k, alive at k
        alive_next = death > k
        nxt = y if k == K - 1 else M[NEVER][:, k + 1]
        M[NEVER][:, k] = Reg(kind, seed=seed).fit(F[fs, k], np.where(alive_next, nxt, 0.0)[fs]).predict(F[:, k])
        for a in range(NA):
            # natural-timing switch d_a: next value = Q+(., a) if the unit starts at k+1 (any class), else Mnat
            if k == K - 1:
                nx = y
            else:
                nx = np.where(start == k + 1, Qp[a][:, k + 1], Mnat[a][:, k + 1])
            Mnat[a][:, k] = Reg(kind, seed=seed).fit(F[fs, k], np.where(alive_next, nx, 0.0)[fs]).predict(F[:, k])
            if k == K - 1:
                continue
            Xs, ys = [], []
            for s in range(k + 1, K):
                r = s * NA + a
                nx = Qp[a][:, k + 1] if s == k + 1 else M[r][:, k + 1]
                Xs.append(pre_design(F[fs, k], s - k, kind))
                ys.append(np.where(alive_next, nx, 0.0)[fs])
            L = Reg(kind, seed=seed).fit(np.concatenate(Xs), np.concatenate(ys))
            for s in range(k + 1, K):
                M[s * NA + a][:, k] = L.predict(pre_design(F[:, k], s - k, kind))
    return Qp, M, Mnat


# ------------------------------------------------------------------ influence functions on a test fold
def eif_family(start, cls, death, y, h, pi, Qp, M, pi_min=PI_MIN, den_min=DEN_MIN):
    """Phi (R, m) uncentred EIF values; also IPW weights / follower indicators for the reference estimators."""
    m = len(y)
    cumu = np.cumprod(1 - h, axis=1)                                 # P(no start through k)
    Phi = np.zeros((R, m))
    W = np.zeros((R, m))
    for r in range(R):
        s, a = regime(r)
        phi = Qp[a][:, 0].copy() if s == 0 else M[r][:, 0].astype(float)
        for k in range(min(s, K)):
            C = ((start > k) & (death >= k)) / np.clip(cumu[:, k], den_min, None)
            nxt = y if k == K - 1 else (Qp[a][:, k + 1] if k + 1 == s else M[r][:, k + 1])
            phi += C * (np.where(death > k, nxt, 0.0) - M[r][:, k])
        died_before = (start > death) & (death < s)                  # died untreated before s: follows g_{s,a}
        last = np.minimum(death, K - 1)
        if s < K:
            prev = cumu[:, s - 1] if s > 0 else 1.0
            den = np.clip(prev * h[:, s] * np.clip(pi[:, s, a], pi_min, None), den_min, None)
            hit = (start == s) & (cls == a) & (death >= s)
            phi += hit / den * (y - Qp[a][:, s])
            W[r] = hit / den + died_before / np.clip(cumu[np.arange(m), last], den_min, None)
        else:
            W[r] = (start == K) / np.clip(cumu[np.arange(m), last], den_min, None)
        Phi[r] = phi
    return Phi, W


def eif_natural(start, cls, death, y, pi, Qp, Mnat, pi_min=PI_MIN):
    Phi = np.zeros((NA, len(y)))
    for a in range(NA):
        phi = np.where(start == 0, Qp[a][:, 0], Mnat[a][:, 0]).astype(float)
        for k in range(K):
            U = (start > k) & (death >= k)
            nxt = y if k == K - 1 else np.where(start == k + 1, Qp[a][:, k + 1], Mnat[a][:, k + 1])
            phi += U * (np.where(death > k, nxt, 0.0) - Mnat[a][:, k])
            hit = (start == k) & (cls == a) & (death >= k)
            phi += hit / np.clip(pi[:, k, a], pi_min, None) * (y - Qp[a][:, k])
        Phi[a] = phi
    return Phi


def estimate(d, kind="logit", folds=5, seed=0, pi_min=PI_MIN, den_min=DEN_MIN, fitter=None):
    """Cross-fitted estimates. Returns dict with EIF matrices and reference estimators."""
    F, start, cls, death, y = d["F"], d["start"], d["cls"], d["death"], d["y"]
    n = len(y)
    fold = np.random.default_rng(seed).permutation(n) % folds
    Phi, W = np.zeros((R, n)), np.zeros((R, n))
    PhiN = np.zeros((NA, n))
    plug, plugN = np.zeros((R, n)), np.zeros((NA, n))
    pi_all = np.zeros((n, K, NC))
    h_all = np.zeros((n, K))
    for f in range(folds):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        beta = hazard_model(F, start, death, tr)
        h = sig(F[te] @ beta)
        cm = class_model(F, start, cls, death, tr, "logit", seed)   # class model: multinomial logistic (plan 4.1)
        pi = class_prob(cm, F[te])
        Qp, M, Mnat = (fitter or (lambda d_, tr_, sd: fit_family(d_, tr_, kind, sd)))(d, tr, seed * 100 + f)
        Qp, M, Mnat = Qp[:, te], M[:, te], Mnat[:, te]
        args = (start[te], cls[te], death[te], y[te])
        Phi[:, te], W[:, te] = eif_family(*args, h, pi, Qp, M, pi_min, den_min)
        PhiN[:, te] = eif_natural(*args, pi, Qp, Mnat, pi_min)
        for r in range(R):
            s, a = regime(r)
            plug[r, te] = Qp[a][:, 0] if s == 0 else M[r][:, 0]
        plugN[:, te] = np.where(start[te] == 0, Qp[:, :, 0], Mnat[:, :, 0])
        pi_all[te], h_all[te] = pi, h
    ipw = (W * y[None, :]).sum(1) / np.maximum(W.sum(1), 1e-12)
    ipw_infl = W * (y[None, :] - ipw[:, None]) / np.maximum(W.mean(1, keepdims=True), 1e-12)
    foll = W > 0
    naive = np.array([y[f_].mean() if f_.any() else np.nan for f_ in foll])
    ess = W.sum(1) ** 2 / np.maximum((W ** 2).sum(1), 1e-12)
    return dict(Phi=Phi, PhiN=PhiN, plug=plug.mean(1), plugN=plugN.mean(1), ipw=ipw, ipw_infl=ipw_infl,
                naive=naive, ess=ess, n_follow=foll.sum(1), pi=pi_all, h=h_all)


# ------------------------------------------------------------------ linear functionals and inference
def window_matrix(windows=WINDOWS):
    rows, names = [], []
    for a in range(NA):
        for w, ss in windows.items():
            v = np.zeros(R)
            v[[s * NA + a for s in ss]] = 1.0 / len(ss)
            rows.append(v)
            names.append(f"{w}|{CLS[a]}")
    v = np.zeros(R)
    v[NEVER] = 1.0
    rows.append(v)
    names.append("never")
    return np.array(rows), names


def contrast_matrix(windows=WINDOWS):
    """P1 timing (first window - last window, and each window - never) and P2 class contrasts per window."""
    Wm, names = window_matrix(windows)
    idx = {nm: i for i, nm in enumerate(names)}
    wl = list(windows)
    rows, cn = [], []
    for a in range(NA):
        rows.append(Wm[idx[f"{wl[0]}|{CLS[a]}"]] - Wm[idx[f"{wl[-1]}|{CLS[a]}"]])
        cn.append(f"P1 {CLS[a]}: {wl[0]} - {wl[-1]}")
    for w in wl:
        for a in range(NA):
            rows.append(Wm[idx[f"{w}|{CLS[a]}"]] - Wm[idx["never"]])
            cn.append(f"P1 {w}|{CLS[a]} - never")
    for w in wl:
        for (a, b, lab) in ((0, 1, "+anti-MRSA (A-B)"), (0, 2, "+broad GN (A-C)"), (1, 3, "broad vs narrow (B-D)")):
            rows.append(Wm[idx[f"{w}|{CLS[a]}"]] - Wm[idx[f"{w}|{CLS[b]}"]])
            cn.append(f"P2 {w}: {lab}")
    return np.array(rows), cn


def projection_basis(deg=3):
    x = np.arange(K) / (K - 1) * 2 - 1
    V, _ = np.linalg.qr(np.vander(x, deg + 1, increasing=True))
    V *= np.sqrt(K)
    B = np.zeros((R, deg + 1 + 2 * (NA - 1) + 1))
    for s in range(K):
        for a in range(NA):
            r = s * NA + a
            B[r, :deg + 1] = V[s]
            if a > 0:
                B[r, deg + a] = 1.0
                B[r, deg + NA - 1 + a] = x[s]
    B[NEVER, -1] = 1.0
    return B


def projection_matrix(deg=3):
    B = projection_basis(deg)
    return B @ np.linalg.solve(B.T @ B, B.T)


def linear(Lm, Phi):
    """Estimates and SEs of L theta from uncentred EIF values."""
    T = Lm @ Phi
    est = T.mean(1)
    infl = T - est[:, None]
    return est, infl.std(1, ddof=1) / np.sqrt(Phi.shape[1]), infl


def supt_crit(infl, alpha=0.05, B=4000, seed=0):
    """Simultaneous critical value by the Gaussian multiplier bootstrap on centred influence values."""
    n = infl.shape[1]
    se = infl.std(1, ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(seed)
    mx = np.empty(B)
    for b in range(0, B, 500):
        g = rng.standard_normal((n, min(500, B - b)))
        mx[b:b + g.shape[1]] = np.abs((infl @ g) / n / se[:, None]).max(0)
    return float(np.quantile(mx, 1 - alpha))


def additivity_wald(Phi, windows=WINDOWS):
    """Wald test that the window x class table (excluding never) is additive in window and class."""
    Wm, names = window_matrix(windows)
    Wm = Wm[:-1]
    nw = len(windows)
    est, _, infl = linear(Wm, Phi)
    X = np.zeros((NA * nw, 1 + (nw - 1) + (NA - 1)))
    for a in range(NA):
        for j in range(nw):
            row = a * nw + j
            X[row, 0] = 1
            if j > 0:
                X[row, j] = 1
            if a > 0:
                X[row, nw - 1 + a] = 1
    Pm = np.eye(len(X)) - X @ np.linalg.pinv(X)
    res = Pm @ est
    V = Pm @ np.cov(infl) @ Pm.T / Phi.shape[1]
    stat = float(res @ np.linalg.pinv(V, rcond=1e-10) @ res)
    df = len(X) - X.shape[1]
    from scipy.stats import chi2
    return stat, df, float(chi2.sf(stat, df))
