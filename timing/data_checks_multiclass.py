"""Data-level go/no-go checks for the multi-valued extension (initial regimen class x start window).

Check 1  regimen class audit: drug sets of the initial regimen, C1/C2 and D_bl/D_fq splits, carbapenems, class E,
         staggered starts (anti-MRSA first, gram-negative agent added hours later), class stability at 6 h / 24 h
Check 2  positivity and cell sizes: starters and 30-day deaths per (window x class); cross-fitted multinomial
         propensity of the class (covariates at the start step) and of the joint cell (covariates at t0), with
         IPW effective sample sizes
Check 3  culture-result timing: turnaround (storetime - charttime) by specimen group, share of decision points with an
         organism / susceptibility result within 24/48/72/168 h of t0, bottle gram stains of positive blood cultures,
         respiratory gram stains, MRSA nares screens, and anti-MRSA / broad gram-negative coverage still active 72 h
         after the start
storetime is "the time of the last known update" (MIMIC-IV docs), so result times are upper bounds: interim
reports (preliminary identification, 'no growth to date') are not captured.

Aggregate output only; counts below 10 are suppressed. Individual-level data stay in memory.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mimic"))
from safe import LOCAL_DIR, MIN_CELL, connect, sanitize, suppress  # noqa: E402

D = LOCAL_DIR / "derived" / "timing"
SYSTEMIC = ("IV", "PB", "IM", "PO", "PO/NG", "ORAL", "NG", "IV INFUSION", "J TUBE", "G TUBE", "ND")
ENTERAL = ("PO", "PO/NG", "ORAL", "NG", "J TUBE", "G TUBE", "ND")
EXCLUDE_DRUG = ("%oral%", "%enema%", "%lock%", "%pharmacy to dose%", "%intrathecal%", "%desensitization%")
REGIMEN_H = 3.0                                     # initial regimen = orders started within 3 h of the first start
DEATH_H = 720.0                                     # 30-day mortality from t0
WINDOWS = ["0-3h", "3-6h", "6-12h", "12-24h", "24-48h", "never(48h)"]
CLASSES = ["A", "B", "C1", "C2", "D_bl", "D_fq", "E"]
COARSE = {"A": "A", "B": "B", "C1": "C", "C2": "C", "D_bl": "D", "D_fq": "D", "E": "E"}

# generic name patterns (lower-case antibiotic names)
GENERIC = [
    ("vancomycin", r"vancomycin"), ("linezolid", r"linezolid"), ("daptomycin", r"daptomycin"),
    ("ceftaroline", r"ceftaroline"), ("pip-tazo", r"piperacillin|zosyn"), ("cefepime", r"cefepime"),
    ("ceftazidime", r"ceftazidime"), ("ceftolozane", r"ceftolozane"), ("meropenem", r"meropenem"),
    ("imipenem", r"imipenem"), ("ertapenem", r"ertapenem"), ("doripenem", r"doripenem"), ("aztreonam", r"aztreonam"),
    ("gentamicin", r"gentamicin"), ("tobramycin", r"tobramycin"), ("amikacin", r"amikacin"),
    ("ceftriaxone", r"ceftriaxone"), ("cefazolin", r"cefazolin"), ("amp-sulbactam", r"ampicillin.*sulbactam|unasyn"),
    ("ampicillin", r"ampicillin"), ("nafcillin", r"nafcillin"), ("oxacillin", r"oxacillin"), ("penicillin", r"penicillin"),
    ("cefuroxime", r"cefuroxime"), ("cefpodoxime", r"cefpodoxime"), ("cephalexin", r"cephalexin"),
    ("amoxicillin", r"amoxicillin"), ("cefoxitin", r"cefoxitin"), ("cefotaxime", r"cefotaxime"),
    ("cefotetan", r"cefotetan"), ("cefdinir", r"cefdinir"), ("cefadroxil", r"cefadroxil"),
    ("dicloxacillin", r"dicloxacillin"), ("levofloxacin", r"levofloxacin"), ("ciprofloxacin", r"ciprofloxacin"),
    ("moxifloxacin", r"moxifloxacin"), ("metronidazole", r"metronidazole"), ("azithromycin", r"azithromycin"),
    ("doxycycline", r"doxycycline"), ("clindamycin", r"clindamycin"), ("tmp-smx", r"sulfamethoxazole|bactrim"),
    ("nitrofurantoin", r"nitrofurantoin"), ("tigecycline", r"tigecycline"), ("colistin", r"colistin|polymyxin"),
    ("erythromycin", r"erythromycin"), ("rifampin", r"rifampin"), ("fosfomycin", r"fosfomycin"),
]
GROUP = {
    "mrsa": {"vancomycin", "linezolid", "daptomycin", "ceftaroline"},
    "gnb": {"pip-tazo", "cefepime", "ceftazidime", "ceftolozane", "meropenem", "imipenem", "ertapenem", "doripenem",
            "aztreonam"},
    "carb": {"meropenem", "imipenem", "ertapenem", "doripenem"},
    "ag": {"gentamicin", "tobramycin", "amikacin"},
    "bl": {"ceftriaxone", "cefazolin", "amp-sulbactam", "ampicillin", "nafcillin", "oxacillin", "penicillin",
           "cefuroxime", "cefpodoxime", "cephalexin", "amoxicillin", "cefoxitin", "cefotaxime", "cefotetan", "cefdinir",
           "cefadroxil", "dicloxacillin"},
    "fq": {"levofloxacin", "ciprofloxacin", "moxifloxacin"},
}


def log(msg=""):
    print(msg, flush=True)


def sql_list(xs):
    return ", ".join(f"'{x}'" for x in xs)


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b >= MIN_CELL and a >= 0 else "    - "


def share(mask, base=None):
    """'n (x%)' with suppression; base defaults to len(mask)."""
    n, b = int(np.sum(mask)), (len(mask) if base is None else int(base))
    if b < MIN_CELL:
        return f"{'<10':>6s} (  -  )"
    if 0 < n < MIN_CELL or 0 < b - n < MIN_CELL:
        return f"{suppress(n):>6s} (  -  )"
    return f"{n:6,d} ({100 * n / b:4.1f}%)"


def qtiles(x, qs=(10, 25, 50, 75, 90)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < MIN_CELL:
        return "n<10"
    v = np.percentile(x, qs)
    return f"n={len(x):,}  " + "  ".join(f"p{q}={w:6.1f}" for q, w in zip(qs, v))


def generic(name):
    for g, pat in GENERIC:
        if re.search(pat, name):
            return g
    return "other:" + (name.split()[0] if name else "?")


def classify(drugs):
    """Initial regimen class from a set of generic names."""
    has = {k: bool(drugs & v) for k, v in GROUP.items()}
    gn_backbone = has["bl"] or has["fq"] or has["ag"]
    if has["mrsa"] and has["gnb"]:
        return "A"
    if has["gnb"]:
        return "B"
    if has["mrsa"]:
        return "C2" if gn_backbone else "C1"
    if has["bl"]:
        return "D_bl"
    if has["fq"]:
        return "D_fq"
    return "E"


def window(s):
    if s is None or not np.isfinite(s) or s > 15:
        return "never(48h)"
    return WINDOWS[0] if s == 0 else WINDOWS[1] if s == 1 else WINDOWS[2] if s <= 3 else WINDOWS[3] if s <= 7 else WINDOWS[4]


# ------------------------------------------------------------------ data pulls (kept in memory, never printed)
def pull(con):
    coh = pd.read_parquet(D / "cohort.parquet")
    con.register("coh", coh[["stay_id", "hadm_id", "t0"]])
    excl = " and ".join(f"lower(a.antibiotic) not like '{p}'" for p in EXCLUDE_DRUG)
    rx = con.sql(f"""
      select c.stay_id, lower(a.antibiotic) drug, a.route,
             date_diff('minute', c.t0, a.starttime) / 60.0 st_h,
             date_diff('minute', c.t0, coalesce(a.stoptime, a.starttime + interval 24 hour)) / 60.0 sp_h
      from coh c join mimiciv_derived.antibiotic a on a.hadm_id = c.hadm_id
      where a.route in ({sql_list(SYSTEMIC)}) and {excl} and a.starttime > c.t0
        and a.starttime <= c.t0 + interval 168 hour""").df()
    mi = con.sql("""
      select c.stay_id, m.micro_specimen_id sid, m.spec_type_desc spec, m.test_name test, m.org_itemid, m.org_name,
             m.ab_name is not null has_ab,
             date_diff('minute', c.t0, coalesce(m.charttime, cast(m.chartdate as timestamp))) / 60.0 ct_h,
             date_diff('minute', c.t0, coalesce(m.storetime, cast(m.storedate as timestamp) + interval 12 hour)) / 60.0 sto_h,
             m.storetime is null and m.storedate is not null store_dateonly,
             m.storetime is null and m.storedate is null store_missing,
             case when upper(m.test_name) like '%GRAM STAIN%' then
               (upper(m.comments) like '%GRAM POSITIVE%' or upper(m.comments) like '%GRAM NEGATIVE%'
                or upper(m.comments) like '%BUDDING YEAST%') end gs_org
      from coh c join mimiciv_hosp.microbiologyevents m on m.hadm_id = c.hadm_id
      where coalesce(m.charttime, cast(m.chartdate as timestamp))
            between c.t0 - interval 72 hour and c.t0 + interval 72 hour""").df()
    return coh, rx, mi


def panel_features(coh):
    pan = pd.read_parquet(D / "panel.parquet").sort_values(["stay_id", "k"])
    cols = ["sofa24", "cardio", "resp", "renal", "cns", "mbp_min", "hr", "rr", "temp_max", "spo2_min", "lactate",
            "wbc", "platelet", "creatinine", "ne_dose", "invasive_vent"]
    pan[cols] = pan.groupby("stay_id")[cols].ffill()
    pan["m_lac_ever"] = pan.groupby("stay_id")["m_lactate"].cummax()
    st = coh[["stay_id", "age", "female", "charlson", "admission_type", "first_careunit", "icu_to_t0_h"]].copy()
    st["emerg"] = st.admission_type.astype(str).str.contains("EMER|URGENT", case=False).astype(float)
    for u in ("MICU", "SICU", "CVICU", "TSICU", "CCU", "Neuro"):
        st["cu_" + u] = st.first_careunit.astype(str).str.contains(u, case=False).astype(float)
    st["log_icu_t0"] = np.log1p(st.icu_to_t0_h.clip(lower=0))
    st = st.drop(columns=["admission_type", "first_careunit", "icu_to_t0_h"])
    return pan, cols + ["m_lac_ever"], st


def design(pan, cols, st, stay_k):
    """Covariates at (stay_id, k) pairs, medians imputed, missing indicators for labs; standardized."""
    x = stay_k.merge(pan[["stay_id", "k"] + cols], on=["stay_id", "k"], how="left").merge(st, on="stay_id", how="left")
    feats = [c for c in x.columns if c not in ("stay_id", "k")]
    for c in ("lactate", "wbc", "platelet", "creatinine", "mbp_min", "temp_max", "spo2_min", "hr", "rr"):
        x["miss_" + c] = x[c].isna().astype(float)
        feats.append("miss_" + c)
    x["ne_on"] = (x.ne_dose.fillna(0) > 0).astype(float)
    x["lactate"] = np.log1p(x.lactate)
    feats.append("ne_on")
    X = x[feats].astype(float)
    X = X.fillna(X.median())
    X = (X - X.mean()) / X.std().replace(0, 1)
    return X.to_numpy()


def crossfit_proba(X, y, labels, folds=5, seed=0, C=1.0):
    from sklearn.linear_model import LogisticRegression
    yi = np.array([labels.index(v) for v in y])
    P = np.zeros((len(y), len(labels)))
    f = np.random.default_rng(seed).permutation(len(y)) % folds
    for k in range(folds):
        tr, te = f != k, f == k
        m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], yi[tr])
        P[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
    return P, yi


def ess_report(P, yi, labels, title):
    """Overlap relative to the cell's marginal share pi: r = e(X) / pi. ESS of the IPW weights 1/e on the cell's own
    units, unclipped and with e clipped at 0.1 pi; share of all units with r < 0.1 (near-violations)."""
    log(f"   {title}")
    log("     cell          n_obs   pi   | own units r=e/pi p1/p5/median | all units r<0.1 | ESS raw  ESS/n | ESS clip ESS/n")
    for j, lab in enumerate(labels):
        own = yi == j
        n = int(own.sum())
        if n < MIN_CELL:
            log(f"     {lab:12s} {suppress(n):>7s}")
            continue
        pi = own.mean()
        r = P[:, j] / pi
        q = np.percentile(r[own], [1, 5, 50])
        w = 1 / P[own, j]
        wc = 1 / np.clip(P[own, j], 0.1 * pi, None)
        ess, essc = w.sum() ** 2 / (w ** 2).sum(), wc.sum() ** 2 / (wc ** 2).sum()
        log(f"     {lab:12s} {n:7,d} {pi:6.3f} | {q[0]:5.2f} / {q[1]:5.2f} / {q[2]:5.2f}           | {100 * (r < 0.1).mean():5.1f}%"
            f"         | {ess:7.0f}  {ess / n:4.2f}  | {essc:7.0f}  {essc / n:4.2f}")


# ------------------------------------------------------------------ check 1 + 2
def regimens(coh, rx):
    rx = rx.copy()
    rx["g"] = rx.drug.map(generic)
    oral_vanco = (rx.g == "vancomycin") & rx.route.isin(ENTERAL)
    rx.loc[oral_vanco, "g"] = "vancomycin_enteral"                 # C. difficile therapy, not anti-MRSA
    dp = coh[["stay_id", "abx_h", "death_h"]].copy()
    dp["s"] = np.floor(dp.abx_h / 3)
    dp["win"] = [window(v) for v in dp.s]
    dp["death30"] = (dp.death_h <= DEATH_H).astype(int)
    start = dp.set_index("stay_id").abx_h
    rx["rel"] = rx.st_h - rx.stay_id.map(start)                    # hours after the first start
    rx = rx[rx.rel >= -1e-9]
    first = rx[rx.rel <= REGIMEN_H]
    sets = first.groupby("stay_id").g.apply(lambda v: frozenset(v))
    sets6 = rx[rx.rel <= 6].groupby("stay_id").g.apply(frozenset)
    sets24 = rx[rx.rel <= 24].groupby("stay_id").g.apply(frozenset)
    dp["set"] = dp.stay_id.map(sets)
    st48 = dp.win != "never(48h)"
    dp["cls"] = None
    dp.loc[st48, "cls"] = dp.loc[st48, "set"].map(classify)
    dp["cls6"] = dp.stay_id.map(sets6).map(lambda v: classify(v) if isinstance(v, frozenset) else None)
    dp["cls24"] = dp.stay_id.map(sets24).map(lambda v: classify(v) if isinstance(v, frozenset) else None)
    # first time (h after the first start) each drug group appears
    for k, v in GROUP.items():
        t = rx[rx.g.isin(v)].groupby("stay_id").rel.min()
        dp["t_" + k] = dp.stay_id.map(t)
    return dp, rx


def check1(dp, rx):
    s = dp[dp.win != "never(48h)"]
    n = len(s)
    log(f"\n== CHECK 1: initial regimen (orders within {REGIMEN_H:.0f} h of the first start); starters within 48 h: {n:,}")
    log("   class definitions: A anti-MRSA + broad GN (antipseudomonal or carbapenem); B broad GN, no anti-MRSA;")
    log("   C1 anti-MRSA without any GN agent; C2 anti-MRSA + narrow GN backbone (non-antipseudomonal beta-lactam,")
    log("   FQ or aminoglycoside); D_bl narrow beta-lactam (+/- FQ), no anti-MRSA; D_fq FQ without beta-lactam; E other")
    for c in CLASSES:
        log(f"   {c:5s} {share(s.cls == c)}")
    log("   -- composition checks")
    A, B = s[s.cls == "A"], s[s.cls == "B"]
    log(f"   carbapenem in A: {share(A.set.map(lambda v: bool(v & GROUP['carb'])))};  in B: "
        f"{share(B.set.map(lambda v: bool(v & GROUP['carb'])))}")
    log(f"   aminoglycoside anywhere in initial regimen: {share(s.set.map(lambda v: bool(v & GROUP['ag'])))}")
    log(f"   metronidazole in initial regimen: {share(s.set.map(lambda v: 'metronidazole' in v))}")
    log(f"   >= 2 distinct agents: {share(s.set.map(len) >= 2)}")
    log(f"   enteral vancomycin only (C. difficile therapy; class E): "
        f"{share(s.set.map(lambda v: v == frozenset({'vancomycin_enteral'})))}")
    C2 = s[s.cls == "C2"]
    for nm, grp in (("narrow beta-lactam", "bl"), ("FQ", "fq"), ("aminoglycoside", "ag")):
        log(f"   C2 backbone includes {nm:18s}: {share(C2.set.map(lambda v: bool(v & GROUP[grp])))}")
    log("   -- most common initial regimens (drug sets, decision points)")
    top = s.set.map(lambda v: " + ".join(sorted(v))).value_counts()
    for k, c in top.head(25).items():
        if c >= MIN_CELL:
            log(f"   {c:6,d} ({100 * c / n:4.1f}%)  [{classify(frozenset(k.split(' + ')))}] {k}")
    log("   -- class E composition (agents, share of E decision points)")
    E = s[s.cls == "E"]
    cnt = pd.Series([g for v in E.set for g in v]).value_counts()
    for k, c in cnt.head(12).items():
        if c >= MIN_CELL:
            log(f"   {c:6,d} ({100 * c / len(E):4.1f}%)  {k}")
    log("   -- staggered starts: agents added after the initial 3-h regimen (cumulative share by hours after first start)")
    def added(sub, grp, title):
        t = sub["t_" + grp]
        cells = "  ".join(f"<={h:>2d}h {share((t > REGIMEN_H) & (t <= h), len(sub))}" for h in (6, 12, 24, 48))
        log(f"   {title:38s} n={len(sub):5,d}  {cells}")
    added(s[s.cls == "C1"], "gnb", "C1 -> broad GN added")
    t_any = s[["t_gnb", "t_bl", "t_fq", "t_ag"]].min(axis=1)
    c1 = s[s.cls == "C1"].assign(t_gnany=t_any[s.cls == "C1"])
    cells = "  ".join(f"<={h:>2d}h {share((c1.t_gnany > REGIMEN_H) & (c1.t_gnany <= h), len(c1))}" for h in (6, 12, 24, 48))
    log(f"   {'C1 -> any GN agent added':38s} n={len(c1):5,d}  {cells}")
    added(s[s.cls == "C2"], "gnb", "C2 -> broad GN added")
    added(s[s.cls == "B"], "mrsa", "B -> anti-MRSA added")
    added(s[s.cls.isin(["D_bl", "D_fq"])], "gnb", "D -> broad GN added (escalation)")
    added(s[s.cls.isin(["D_bl", "D_fq"])], "mrsa", "D -> anti-MRSA added")
    added(s[s.cls == "E"], "gnb", "E -> broad GN added")
    log("   -- class stability: class from orders within 3 h (rows) vs within 6 h / 24 h (share staying in the same class)")
    for c in CLASSES:
        g = s[s.cls == c]
        log(f"   {c:5s} n={len(g):5,d}  same at 6 h {share(g.cls6 == c)}   same at 24 h {share(g.cls24 == c)}   "
            f"-> A by 24 h {share(g.cls24 == 'A')}")
    log("   -- start window x class (row: window; share of the window's starters)")
    for w in WINDOWS[:-1]:
        g = s[s.win == w]
        log(f"   {w:7s} n={len(g):5,d}  " + "  ".join(f"{c}:{pct((g.cls == c).sum(), len(g))}" for c in CLASSES))


def cell_table(dp, classes, mapper, title):
    log(f"   {title}: starters / 30-day deaths / mortality (pass: >= 100 starters and >= 20 deaths)")
    hdr = "   window     " + "".join(f"{c:>20s}" for c in classes)
    log(hdr)
    ok = tot = 0
    for w in WINDOWS[:-1]:
        g = dp[dp.win == w]
        row = []
        for c in classes:
            h = g[g.cls.map(mapper) == c]
            n, d = len(h), int(h.death30.sum())
            tot += 1
            ok += (n >= 100) and (d >= 20)
            dd = suppress(d) if n - d >= MIN_CELL or d == 0 else "<10*"
            mort = pct(d, n) if d >= MIN_CELL and n - d >= MIN_CELL else "  -  "
            mark = "" if (n >= 100 and d >= 20) else "x"
            row.append(f"{suppress(n):>6s}/{dd:>5s}/{mort:>6s}{mark:1s}")
        log(f"   {w:9s}  " + "".join(f"{r:>20s}" for r in row))
    nv = dp[dp.win == "never(48h)"]
    log(f"   never(48h): {len(nv):,} / {suppress(int(nv.death30.sum()))} / {pct(nv.death30.sum(), len(nv))}")
    log(f"   cells passing: {ok} of {tot}  (x = fails)")


def check2(dp, pan, cols, st):
    log("\n== CHECK 2: positivity and cell sizes")
    cell_table(dp, CLASSES, lambda v: v, "fine cells (5 windows x 7 classes)")
    cell_table(dp, ["A", "B", "C", "D", "E"], lambda v: COARSE.get(v), "coarse classes (C = C1+C2, D = D_bl+D_fq)")
    dp = dp.copy()
    dp["win3"] = dp.win.map({"0-3h": "0-6h", "3-6h": "0-6h", "6-12h": "6-24h", "12-24h": "6-24h",
                             "24-48h": "24-48h", "never(48h)": "never(48h)"})
    log("   coarse windows (0-6, 6-24, 24-48 h) x coarse classes: starters / deaths / mortality")
    for w in ("0-6h", "6-24h", "24-48h"):
        g = dp[dp.win3 == w]
        cells = []
        for c in ("A", "B", "C", "D", "E"):
            h = g[g.cls.map(COARSE.get) == c]
            n, d = len(h), int(h.death30.sum())
            cells.append(f"{c}: {suppress(n)}/{suppress(d)}/{pct(d, n).strip()}")
        log(f"   {w:7s} " + "   ".join(cells))
    # propensity of the class among starters, covariates at the start step
    s = dp[dp.win != "never(48h)"].copy()
    s["k"] = s.s.astype(int)
    Xs = design(pan, cols, st, s[["stay_id", "k"]])
    win_d = pd.get_dummies(s.win).astype(float).to_numpy()
    Xs = np.hstack([Xs, win_d])
    P, yi = crossfit_proba(Xs, s.cls.tolist(), CLASSES)
    log("   -- class propensity given covariates at the start step and the start window (5-fold cross-fitted multinomial)")
    ess_report(P, yi, CLASSES, "fine classes")
    Pc, yc = crossfit_proba(Xs, s.cls.map(COARSE.get).tolist(), ["A", "B", "C", "D", "E"])
    ess_report(Pc, yc, ["A", "B", "C", "D", "E"], "coarse classes")
    # joint cell given covariates at t0 (static view of the joint treatment), all decision points
    a = dp.copy()
    a["cell"] = np.where(a.win == "never(48h)", "never", a.win + "|" + a.cls.map(COARSE.get).fillna(""))
    a["k"] = -1
    Xa = design(pan, cols, st, a[["stay_id", "k"]])
    labels = sorted(a.cell.unique())
    Pa, ya = crossfit_proba(Xa, a.cell.tolist(), labels)
    log("   -- joint cell (window x coarse class, or never within 48 h) given covariates at t0, all decision points")
    log("      (static diagnostic: the analysis model is sequential, so this overstates the information loss)")
    ess_report(Pa, ya, labels, "joint cells")


# ------------------------------------------------------------------ check 3
def spec_group(spec):
    u = str(spec).upper()
    if u.startswith("BLOOD CULTURE") or u.startswith("FLUID RECEIVED IN BLOOD CULTURE"):
        return "blood"
    if u.startswith("URINE"):
        return "urine"
    if u in ("SPUTUM", "BRONCHOALVEOLAR LAVAGE", "MINI-BAL", "BRONCHIAL WASHINGS", "TRACHEAL ASPIRATE") \
            or u.startswith("BRONCHIAL BRUSH"):
        return "resp"
    if u in ("MRSA SCREEN", "STAPH AUREUS SWAB"):
        return "screen"
    if u in ("CATHETER TIP-IV", "CSF;SPINAL FLUID", "PERITONEAL FLUID", "PLEURAL FLUID", "SWAB", "TISSUE",
             "FLUID,OTHER", "ABSCESS", "JOINT FLUID", "BILE", "FOREIGN BODY", "DIALYSIS FLUID", "FLUID WOUND"):
        return "other"
    return "excluded"


def check3(coh, dp, rx, mi):
    log("\n== CHECK 3: culture-result timing (storetime = last known update, so result times are upper bounds)")
    n_dp = len(coh)
    mi = mi.copy()
    mi["grp"] = mi.spec.map(spec_group)
    mi["test_u"] = mi.test.astype(str).str.upper()
    real_org = mi.org_name.notna() & (mi.org_itemid != 90856) & (mi.org_name.astype(str).str.upper() != "CANCELLED")
    mi["org"] = real_org
    mi["bact"] = real_org & ~mi.org_name.astype(str).str.upper().str.contains("YEAST|CANDIDA|FUNG|ASPERGILL")
    log(f"   microbiology rows in t0-72h..t0+72h: storetime missing {pct(mi.store_missing.sum(), len(mi))}, "
        f"date only {pct(mi.store_dateonly.sum(), len(mi))} (date-only set to noon)")
    cult = mi[mi.test_u.str.contains("CULTURE") & mi.grp.isin(["blood", "urine", "resp", "other"])]
    # specimen-level turnaround
    log("   -- turnaround (h, storetime - charttime) per specimen, specimens charted t0-24h..t0+48h")
    sp = cult[(cult.ct_h >= -24) & (cult.ct_h <= 48)]
    g = sp.groupby(["grp", "sid"])
    spec = pd.DataFrame({"ct": g.ct_h.min(),
                         "t_org": sp[sp.bact].groupby(["grp", "sid"]).sto_h.min(),
                         "t_ab": sp[sp.has_ab].groupby(["grp", "sid"]).sto_h.min(),
                         "t_neg": sp[~sp.org].groupby(["grp", "sid"]).sto_h.max()})
    spec["neg"] = spec.t_org.isna() & sp.groupby(["grp", "sid"]).org.max().eq(False)
    for grp in ("blood", "urine", "resp", "other"):
        x = spec.loc[grp] if grp in spec.index.get_level_values(0) else spec.iloc[:0]
        log(f"   {grp:6s} specimens {len(x):6,d}; bacterial organism {pct(x.t_org.notna().sum(), len(x))}")
        log(f"          organism ID     {qtiles(x.t_org - x.ct)}")
        log(f"          susceptibility  {qtiles(x.t_ab - x.ct)}")
        if grp == "blood":
            log(f"          final negative  {qtiles((x.t_neg - x.ct)[x.neg])}")
    bott = mi[mi.test_u.str.contains("BOTTLE GRAM STAIN") & (mi.grp == "blood") & (mi.ct_h >= -24) & (mi.ct_h <= 48)]
    bs = bott.groupby("sid").agg(ct=("ct_h", "min"), sto=("sto_h", "min"))
    log(f"   positive blood culture bottle gram stain (specimens {len(bs):,}): {qtiles(bs.sto - bs.ct)}")
    rgs = mi[mi.test_u.str.contains("GRAM STAIN") & (mi.grp == "resp") & (mi.ct_h >= -24) & (mi.ct_h <= 48)]
    rg = rgs.groupby("sid").agg(ct=("ct_h", "min"), sto=("sto_h", "min"), org=("gs_org", "max"))
    log(f"   respiratory gram stain (specimens {len(rg):,}): organisms reported {pct(rg.org.fillna(False).sum(), len(rg))}; "
        f"{qtiles(rg.sto - rg.ct)}")
    # decision-point level: result available by t0 + H
    log(f"   -- decision points (n = {n_dp:,}) with a result available by t0 + H (specimens charted t0-24h..t0+48h)")
    sp_dp = sp.assign(stay=sp.stay_id)
    def first_time(df, col_mask, tcol="sto_h"):
        return df[col_mask].groupby("stay_id")[tcol].min().reindex(coh.stay_id).to_numpy()
    rows = {
        "any bacterial organism ID": first_time(sp_dp, sp_dp.bact),
        "any susceptibility result": first_time(sp_dp, sp_dp.has_ab),
        "blood: organism ID": first_time(sp_dp, sp_dp.bact & (sp_dp.grp == "blood")),
        "blood: susceptibility": first_time(sp_dp, sp_dp.has_ab & (sp_dp.grp == "blood")),
        "blood: positive-bottle gram stain": bott.groupby("stay_id").sto_h.min().reindex(coh.stay_id).to_numpy(),
        "resp: gram stain with organisms": rgs[rgs.gs_org.fillna(False)].groupby("stay_id").sto_h.min()
        .reindex(coh.stay_id).to_numpy(),
    }
    log("     result                              known at t0     <=24h            <=48h            <=72h            <=168h")
    for nm, t in rows.items():
        cells = [share(t <= 0)] + [share(t <= h) for h in (24, 48, 72, 168)]
        log(f"     {nm:34s} " + " ".join(cells))
    # among starters within 48 h: result arriving after the start and within 72 h of it (trigger opportunities)
    s = dp[dp.win != "never(48h)"].set_index("stay_id")
    st_h = s.abx_h.reindex(coh.stay_id).to_numpy()
    started = np.isfinite(st_h) & (coh.stay_id.map(s.cls).notna().to_numpy())
    log(f"   -- starters within 48 h (n = {int(started.sum()):,}): first result after the start and within 24/48/72 h of it")
    for nm in ("any bacterial organism ID", "any susceptibility result", "blood: organism ID", "blood: susceptibility",
               "blood: positive-bottle gram stain"):
        t = rows[nm] - st_h
        cells = [share(((t > 0) & (t <= h))[started], started.sum()) for h in (24, 48, 72)]
        log(f"     {nm:34s} known before start {share((t <= 0)[started], started.sum())}   " + "  ".join(cells))
    # MRSA nares screen
    scr = mi[(mi.grp == "screen") & (mi.ct_h >= -72) & (mi.ct_h <= 48)]
    sc = scr.groupby(["stay_id", "sid"]).agg(ct=("ct_h", "min"), sto=("sto_h", "max"), pos=("org", "max"))
    per = sc.groupby("stay_id").agg(ct=("ct", "min"), pos=("pos", "max"), sto_first=("sto", "min"))
    neg_t = sc[~sc.pos].groupby("stay_id").sto.min()
    log(f"   -- MRSA nares screen charted t0-72h..t0+48h: decision points screened {share(np.isin(coh.stay_id, per.index))}")
    log(f"      positive among screened {share(per.pos.astype(bool))}; turnaround {qtiles(sc.sto - sc.ct)}")
    neg_avail = neg_t.reindex(coh.stay_id).to_numpy()
    cells = "  ".join(f"<={h:>2d}h {share(neg_avail <= h)}" for h in (0, 24, 48, 72))
    log(f"      negative result available by t0 + H (all decision points): {cells}")
    # anti-MRSA and broad GN still active 72 h after start, by information available
    for cls_set, grp, label, info in ((["A", "C1", "C2"], "mrsa", "anti-MRSA", "negative MRSA screen by start+48h"),
                                     (["A", "B"], "gnb", "broad GN", "any susceptibility result by start+48h")):
        sub = s[s.cls.isin(cls_set)]
        act = rx[rx.g.isin(GROUP[grp])].merge(sub[["abx_h"]], left_on="stay_id", right_index=True)
        tt = act.abx_h + 72
        on = act[(act.st_h <= tt) & (act.sp_h > tt)].stay_id.unique()
        on12 = act[(act.st_h <= tt + 12) & (act.sp_h > tt - 12)].stay_id.unique()
        alive72 = (sub.death_h.isna() | (sub.death_h > sub.abx_h + 72))
        if grp == "mrsa":
            flag = (neg_t.reindex(sub.index) <= sub.abx_h + 48).fillna(False)
        else:
            tab = pd.Series(rows["any susceptibility result"], index=coh.stay_id.to_numpy())
            flag = (tab.reindex(sub.index) <= sub.abx_h + 48).fillna(False)
        log(f"   -- {label} still active at start+72h among {'/'.join(cls_set)} starters alive at start+72h")
        for nm, m in (("with " + info, flag & alive72), ("without", ~flag & alive72)):
            g2 = sub[m]
            log(f"      {nm:45s} {share(np.isin(g2.index, on), len(g2))}   (+/-12 h tolerance: "
                f"{share(np.isin(g2.index, on12), len(g2)).strip()})")


def main():
    t0 = time.time()
    con = connect(read_only=True)
    try:
        coh, rx, mi = pull(con)
    except Exception as err:                                               # noqa: BLE001
        log("ERROR " + sanitize(err))
        raise SystemExit(1)
    dp, rx = regimens(coh, rx)
    pan, cols, st = panel_features(coh)
    check1(dp, rx)
    check2(dp, pan, cols, st)
    check3(coh, dp, rx, mi)
    log(f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
