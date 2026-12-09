"""Refit-bootstrap FQE / DM intervals on MIMIC-IV (plan section 11.13; post hoc supplement to section 11.10).

For one random split seed the policies are re-learned on half A exactly as in evalbench_real.run_seed (same seeds),
and the FQE / DM point estimates on half B are recomputed with the same patient folds as evalbench.Nuisance(seed),
to be checked against the stored rows of evalbench_real.csv. Then NB bootstrap resamples of B's patients are drawn;
in each, the whole FQE pipeline is refit (evalbench_robust.fqe_all: two folds by patient, start-value models,
behaviour model for the deadline policy, policy-specific backward wait regressions). Output per policy x FQE kind:
the recomputed point estimate and gain, the refit-bootstrap SE of value and gain, and the 2.5% / 97.5% quantiles of
the bootstrap gains. Aggregate output only.
"""
import time

import numpy as np

import evalbench as eb
from evalbench_robust import fqe_all, split_folds
from semisynth_timing import K


def learn_real(d, seed):
    """Re-learn the policies of evalbench_real.run_seed (same order and seeds); returns their actions on all
    patients (full-process policies) or their class recommendations (class-at-start policies)."""
    act = eb.actions(d)
    perm = np.random.default_rng(100 + seed).permutation(d.n)
    A, B = np.sort(perm[: d.n // 2]), np.sort(perm[d.n // 2:])
    enc = eb.fit_encoder(d, A, act, seed=seed)
    E, Bnet, Qnet = eb.encode(enc, d.pre, d.F)
    Phi_deep, Phi_lin = np.concatenate([E, d.F], -1), d.F
    sm_deep = eb.StartModel("lin", Phi_deep, d, A)
    hd = {"fqi_deep": eb.fqi(Phi_deep, act, d, A, seed=seed),
          "fqi_cql": eb.fqi(Phi_deep, act, d, A, cql=eb.CQL_ALPHA, seed=seed),
          "fqi_lin": eb.fqi(Phi_lin, act, d, A, seed=seed), "sm_deep": sm_deep,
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
    return act, B, X, full, nat


def refit_bootstrap_real(d, seed, NB=30, log=print):
    t0 = time.time()
    act, B, X, full, nat = learn_real(d, seed)
    perm = np.random.default_rng(seed).permutation(B)           # the folds of evalbench.Nuisance(seed=seed)
    folds = [np.sort(perm[: len(B) // 2]), np.sort(perm[len(B) // 2:])]
    point = fqe_all(d, act, B, folds, X, full, nat)
    log(f"   [split {seed}] point estimates ({time.time() - t0:.0f}s)")
    rng = np.random.default_rng(5000 + seed)
    boots = []
    for b in range(NB):
        ub = B[rng.integers(0, len(B), len(B))]
        boots.append(fqe_all(d, act, ub, split_folds(ub, rng), X, full, nat))
        if b == 0:
            log(f"   [split {seed}] first bootstrap replicate ({time.time() - t0:.0f}s)")
    rows = []
    for key, (v, g) in point.items():
        bv = np.array([bt[key][0] for bt in boots])
        bg = np.array([bt[key][1] for bt in boots])
        rows.append(dict(seed=seed, policy=key[0], estimator=key[1], est_check=v, gain_check=g,
                         se_refit=bv.std(ddof=1) if NB > 1 else np.nan,
                         se_gain_refit=bg.std(ddof=1) if NB > 1 else np.nan,
                         gain_q025=np.quantile(bg, 0.025), gain_q975=np.quantile(bg, 0.975), nb=NB))
    return rows
