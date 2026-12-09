"""MIMIC-IV application of the evaluability benchmark (plan section 11, RQ4).

Same policies and OPE methods as evalbench.replicate on the real culture-anchored timing cohort, without ground
truth: for each random split seed, policies are learned on half A and evaluated on half B (nuisances cross-fitted
within B). Reported per method: the estimated gain in 30-day survival over the clinician with its 95% interval,
whether the method would "claim" a significant gain, and how the claims vary across split seeds.
Aggregate output only; counts below 10 are suppressed.
"""
import os
import argparse
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mimic"))
from safe import suppress  # noqa: E402

import evalbench as eb                                          # noqa: E402
import natpol as npl                                            # noqa: E402
from analyze_multiclass_real import build_real                  # noqa: E402
from semisynth_timing import PRE, SIM, K                        # noqa: E402

warnings.filterwarnings("ignore")
OUT = SIM.parent / "evalbench_real.csv"
POLS = ["t4_ice", "fqi_lin", "fqi_deep", "fqi_cql", "fqi_bcq", "natpol_q", "natpol_bcq", "best_single",
        "deadline_6h_A", "forced_s0_A"]
SHOW = ["CONC", "CONC_ADJ", "WIS", "PDWIS", "FQE_hgb", "FQE_deep", "DR_lin", "DR_hgb", "DR_deep", "WDR_deep"]


def load():
    r = build_real(outcome_days=30)
    ctx = np.load(SIM / "context.npz")
    coh = pd.read_parquet(Path(os.environ.get("MIMIC_WORK_DIR", Path.home() / "mimic")) / "derived" / "timing" / "cohort.parquet").sort_values("stay_id")
    assert (coh.stay_id.to_numpy() == ctx["stay_id"]).all(), "context and cohort order differ"
    X, M = ctx["X"].astype(float), ctx["M"].astype(float)
    pre = npl.std(np.concatenate([X[:, :PRE], M[:, :PRE]], -1)).astype(np.float32)
    F = r["F"][:, :, 1:].astype(np.float32)                    # drop the intercept
    return SimpleNamespace(F=F, pre=pre, start=r["start"], cls=r["cls"], death=r["death"], y=r["y"], n=len(r["y"]))


def run_seed(d, seed):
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
    nu = eb.Nuisance(d, act, B, {"lin": Phi_lin, "hgb": Phi_lin, "deep": Phi_deep}, seed=seed)
    Xadj = np.concatenate([d.F[:, 0], d.pre[:, -1]], 1)
    rows, desc = [], {}
    for nm, (kind, fn) in pols.items():
        Phi = Phi_lin if nm == "fqi_lin" else Phi_deep
        if kind == "regime":
            s, c = fn(Phi[:, 0], Bnet[:, 0], Qnet[:, 0])
            pa = np.where(np.arange(K)[None, :] == s[:, None], 1 + c[:, None], 0)
            res = eb.ope_full(d, act, B, eb.pi_onehot(pa), nu, Xadj)
        elif kind == "full":
            pa = fn(None, Phi.reshape(-1, Phi.shape[-1]), Bnet.reshape(-1, eb.NACT), Qnet.reshape(-1, 5)).reshape(d.n, K)
            res = eb.ope_full(d, act, B, eb.pi_onehot(pa), nu, Xadj)
        else:
            S = np.minimum(d.start, K - 1)
            ix = np.arange(d.n)
            rec = fn(None, Phi[ix, S], Bnet[ix, S], Qnet[ix, S])
            res = eb.ope_natclass(d, act, B, rec, nu, Xadj)
            st = B[(d.start[B] < K) & (d.cls[B] >= 0)]
            desc[nm] = "A/B/C/D " + "/".join(f"{(rec[st] == a).mean():.2f}" for a in range(4))
        if kind in ("regime", "full"):
            first = np.where((pa[B] > 0).any(1), (pa[B] > 0).argmax(1), K)
            desc[nm] = (f"policy starts by 6 h {(first <= 2).mean():.2f}, by 48 h {(first < K).mean():.2f}; first-start "
                        "class A/B/C/D " + "/".join(f"{(pa[B][np.arange(len(B)), np.minimum(first, K - 1)] == 1 + a)[first < K].mean():.2f}"
                                                   for a in range(4)))
        rows += pack(seed, nm, res)
    pa = np.where(np.arange(K)[None, :] == 0, 1, 0) * np.ones((d.n, 1), int)
    rows += pack(seed, "forced_s0_A", eb.ope_full(d, act, B, eb.pi_onehot(pa), nu, Xadj))
    rows += pack(seed, "deadline_6h_A", eb.ope_full(d, act, B, eb.pi_deadline(nu.bp), nu, Xadj))
    return rows, desc, float(d.y[B].mean())


def pack(seed, nm, res):
    return [dict(seed=seed, policy=nm, kind=eb.KIND[nm], estimator=e, est=v[0], se=v[1], est_gain=v[2], se_gain=v[3],
                 ess=res["_ess"], wmean=res["_wmean"], agree=res["_agree"]) for e, v in res.items() if not e.startswith("_")]


def report(df, d, descs, clin):
    st = (d.start < K) & (d.cls >= 0)
    print(f"== MIMIC-IV timing cohort: {d.n:,} decision points; started within 48 h {st.mean():.2f}; 30-day survival "
          f"{100 * d.y.mean():.1f}%; clinician class shares A/B/C/D/E " + "/".join(f"{(d.cls[st] == a).mean():.2f}" for a in range(5)))
    print(f"   {df.seed.nunique()} random splits (learn on half, evaluate on the other half); clinician survival in the "
          f"evaluation half {100 * np.mean(clin):.1f}%")
    for p in POLS:
        h = df[df.policy == p]
        if h.empty:
            continue
        ess = h.groupby("seed").ess.first().median()
        print(f"\n   {p} [{eb.KIND[p]}]: median ESS {'<10' if ess < 10 else f'{ess:.0f}'}; agreement with the clinician "
              f"{h.groupby('seed').agree.first().median():.2f}; mean weight {h.groupby('seed').wmean.first().median():.2f}")
        for s, txt in descs.get(p, {}).items():
            print(f"      split {s}: {txt}")
        print("      estimator  gain over the clinician, pp: median across splits [range]; splits with CI above 0 / below 0; "
              "first split's 95% CI")
        for e in SHOW:
            g = h[h.estimator == e].sort_values("seed")
            if g.empty:
                continue
            lo, hi = g.est_gain - 1.96 * g.se_gain, g.est_gain + 1.96 * g.se_gain
            ci = (f"({100 * lo.iloc[0]:+.1f}, {100 * hi.iloc[0]:+.1f})" if np.isfinite(g.se_gain.iloc[0]) else "(no SE)")
            print(f"      {e:9s} {100 * g.est_gain.median():+7.2f} [{100 * g.est_gain.min():+.1f}, {100 * g.est_gain.max():+.1f}]"
                  f" | {(lo > 0).sum()}/{len(g)} above, {(hi < 0).sum()}/{len(g)} below | {ci}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    d = load()
    print(f"   loaded ({time.time() - t0:.0f}s); death within 48 h {suppress(int((d.death <= K - 1).sum()))}", flush=True)
    import json
    meta = OUT.with_suffix(".json")
    rows, descs, clin = [], {}, []
    if OUT.exists() and meta.exists():                            # resume from finished splits
        rows = pd.read_csv(OUT).to_dict("records")
        m = json.loads(meta.read_text())
        descs, clin = {k: {int(s): t for s, t in v.items()} for k, v in m["descs"].items()}, m["clin"]
    done = {r["seed"] for r in rows}
    for s in range(args.seeds):
        if s in done or args.summary_only:
            continue
        r, desc, c = run_seed(d, s)
        rows += r
        clin.append(c)
        for k, v in desc.items():
            descs.setdefault(k, {})[s] = v
        print(f"   split {s} done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)              # checkpoint after every split
        meta.write_text(json.dumps(dict(descs=descs, clin=clin)))
    report(pd.DataFrame(rows), d, descs, clin)


if __name__ == "__main__":
    main()
