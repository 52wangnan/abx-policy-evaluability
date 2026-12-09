"""Culture-anchored ICU decision cohort for antibiotic start-time analysis (v1).

Time zero t0: the first blood culture drawn in the ICU at least 6 h after ICU
admission (and before ICU discharge) with no systemic antibiotic started in the
48 h before it. Time zero does not depend on the antibiotic itself (unlike the
Sepsis-3 suspected-infection time). Adults, first ICU stay per patient; stays
with comfort-measures-only status at or before t0 are excluded.

Treatment: first systemic antibiotic order start after t0 (prescriptions-based
mimic-code antibiotic concept, admission level so ward orders after ICU
discharge are seen). Order start time, not eMAR administration time (v1).

Outputs (local disk only, ~/mimic/derived/timing):
  cohort.parquet  one row per decision point: static covariates, start time,
                  death / discharge times, culture result
  panel.parquet   one row per (decision point, 3-hour step k), k = -8..15
                  (24 h before to 48 h after t0): SOFA components, vitals, labs
                  with measurement indicators, vasopressor, ventilation, status
Printed: counts, distributions and missingness only.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mimic"))
from safe import LOCAL_DIR, connect, sanitize, suppress  # noqa: E402

OUT = LOCAL_DIR / "derived" / "timing"
STEP_H, K, PRE = 3, 16, 8
SYSTEMIC = ("IV", "PB", "IM", "PO", "PO/NG", "ORAL", "NG", "IV INFUSION", "J TUBE", "G TUBE", "ND")
EXCLUDE_DRUG = ("%oral%", "%enema%", "%lock%", "%pharmacy to dose%", "%intrathecal%", "%desensitization%")


def log(msg=""):
    print(msg, flush=True)


def sql_list(xs):
    return ", ".join(f"'{x}'" for x in xs)


def build(con):
    excl = " and ".join(f"lower(antibiotic) not like '{p}'" for p in EXCLUDE_DRUG)
    con.execute(f"""
    create temp table abx as
    select hadm_id, starttime from mimiciv_derived.antibiotic
    where route in ({sql_list(SYSTEMIC)}) and {excl} and starttime is not null""")
    con.execute("""
    create temp table st as
    select d.subject_id, d.hadm_id, d.stay_id, d.icu_intime, d.icu_outtime, d.admission_age, d.gender,
           d.dischtime, a.deathtime, d.dod, a.admission_type, i.first_careunit
    from mimiciv_derived.icustay_detail d
    join mimiciv_hosp.admissions a using (hadm_id)
    join mimiciv_icu.icustays i using (stay_id)
    where d.first_icu_stay and d.admission_age >= 18""")
    con.execute("""
    create temp table bc as
    select hadm_id, micro_specimen_id, coalesce(charttime, cast(chartdate as timestamp)) ct, storetime, org_name
    from mimiciv_hosp.microbiologyevents
    where hadm_id is not null and upper(spec_type_desc) like 'BLOOD CULTURE%'""")
    con.execute("""
    create temp table cand as
    select distinct st.stay_id, st.hadm_id, bc.ct from st join bc using (hadm_id)
    where bc.ct >= st.icu_intime + interval 6 hour and bc.ct < st.icu_outtime""")
    con.execute("""
    create temp table elig as
    select c.stay_id, min(c.ct) t0 from cand c
    where not exists (select 1 from abx where abx.hadm_id = c.hadm_id
                      and abx.starttime between c.ct - interval 48 hour and c.ct)
    group by c.stay_id""")
    n_cand = con.sql("select count(distinct stay_id) from cand").fetchall()[0][0]
    n_elig = con.sql("select count(*) from elig").fetchall()[0][0]
    con.execute("""
    create temp table cmo as
    select e.stay_id from elig e join st using (stay_id)
    join mimiciv_derived.code_status cs on cs.hadm_id = st.hadm_id
    where cs.cmo = 1 and cs.charttime <= e.t0 group by e.stay_id""")
    n_cmo = con.sql("select count(*) from cmo").fetchall()[0][0]
    con.execute("create temp table coh as select e.* from elig e where stay_id not in (select stay_id from cmo)")

    # ---- static covariates, treatment, outcomes
    con.execute(f"""
    create temp table cohort as
    with base as (
      select c.stay_id, st.subject_id, st.hadm_id, c.t0, st.icu_intime, st.icu_outtime, st.admission_age age,
             (st.gender = 'F')::int female, st.admission_type, st.first_careunit,
             date_diff('minute', st.icu_intime, c.t0) / 60.0 icu_to_t0_h,
             date_diff('minute', c.t0, st.icu_outtime) / 60.0 icu_out_h,
             date_diff('minute', c.t0, st.dischtime) / 60.0 disch_h,
             date_diff('minute', c.t0, coalesce(st.deathtime, cast(st.dod as timestamp) + interval 12 hour)) / 60.0 death_h
      from coh c join st using (stay_id)
    ), ab as (
      select c.stay_id, date_diff('minute', c.t0, min(abx.starttime)) / 60.0 abx_h
      from coh c join st using (stay_id) join abx on abx.hadm_id = st.hadm_id and abx.starttime > c.t0
      group by c.stay_id, c.t0
    ), cul as (
      select c.stay_id,
             max((bc.org_name is not null)::int) culture_pos,
             date_diff('minute', c.t0, min(case when bc.org_name is not null then bc.storetime end)) / 60.0 culture_pos_h
      from coh c join st using (stay_id) join bc on bc.hadm_id = st.hadm_id and bc.ct = c.t0
      group by c.stay_id, c.t0
    ), ch as (
      select hadm_id, charlson_comorbidity_index charlson from mimiciv_derived.charlson
    )
    select b.*, ab.abx_h, coalesce(cul.culture_pos, 0) culture_pos, cul.culture_pos_h, ch.charlson
    from base b left join ab using (stay_id) left join cul using (stay_id) left join ch using (hadm_id)""")

    # ---- 3-hour grid, k = -PRE..K-1
    con.execute(f"""
    create temp table grid as
    select c.stay_id, c.hadm_id, c.t0, k,
           c.t0 + to_hours({STEP_H} * k) ts, c.t0 + to_hours({STEP_H} * (k + 1)) te
    from cohort c, range({-PRE}, {K}) r(k)""")
    step = f"floor(date_diff('second', g0.t0, x.charttime) / {STEP_H * 3600})::int"
    span = f"x.charttime >= g0.t0 - interval {PRE * STEP_H} hour and x.charttime < g0.t0 + interval {K * STEP_H} hour"
    con.execute(f"""
    create temp table sofa_k as
    select x.stay_id, floor(date_diff('second', g0.t0, x.endtime) / {STEP_H * 3600})::int k,
           max(x.respiration) resp, max(x.coagulation) coag, max(x.liver) liver, max(x.cardiovascular) cardio,
           max(x.cns) cns, max(x.renal) renal, max(x.sofa_24hours) sofa24
    from mimiciv_derived.sofa x join cohort g0 using (stay_id)
    where x.endtime > g0.t0 - interval {PRE * STEP_H} hour and x.endtime <= g0.t0 + interval {K * STEP_H} hour
    group by all""")
    con.execute(f"""
    create temp table vit_k as
    select x.stay_id, {step} k, avg(x.heart_rate) hr, avg(x.mbp) mbp, min(x.mbp) mbp_min, avg(x.resp_rate) rr,
           max(x.temperature) temp_max, min(x.spo2) spo2_min, count(*) n_vit
    from mimiciv_derived.vitalsign x join cohort g0 using (stay_id) where {span} group by all""")
    labs = {
        "bg": ("lactate", "max(x.lactate) lactate, max((x.lactate is not null)::int) m_lactate"),
        "complete_blood_count": ("wbc", "max(x.wbc) wbc, min(x.platelet) platelet, max((x.wbc is not null)::int) m_wbc"),
        "chemistry": ("creat", "max(x.creatinine) creatinine, max((x.creatinine is not null)::int) m_creat"),
    }
    for tbl, (name, agg) in labs.items():
        con.execute(f"""
        create temp table lab_{name} as
        select g0.stay_id, {step} k, {agg}
        from mimiciv_derived.{tbl} x join cohort g0 on x.hadm_id = g0.hadm_id where {span} group by all""")
    con.execute("""
    create temp table pressor_k as
    select g.stay_id, g.k, max(x.norepinephrine_equivalent_dose) ne_dose
    from grid g join mimiciv_derived.norepinephrine_equivalent_dose x
      on x.stay_id = g.stay_id and x.starttime < g.te and x.endtime > g.ts group by all""")
    con.execute("""
    create temp table vent_k as
    select g.stay_id, g.k, 1 invasive_vent
    from grid g join mimiciv_derived.ventilation x
      on x.stay_id = g.stay_id and x.starttime < g.te and x.endtime > g.ts
    where x.ventilation_status in ('InvasiveVent', 'Tracheostomy') group by all""")
    con.execute(f"""
    create temp table panel as
    select g.stay_id, g.k,
           (g.ts < c.icu_outtime)::int in_icu,
           (c.death_h is null or c.death_h > {STEP_H} * g.k)::int alive,
           (c.abx_h is not null and c.abx_h <= {STEP_H} * (g.k + 1))::int abx_started,
           s.resp, s.coag, s.liver, s.cardio, s.cns, s.renal, s.sofa24,
           v.hr, v.mbp, v.mbp_min, v.rr, v.temp_max, v.spo2_min, coalesce(v.n_vit, 0) n_vit,
           l1.lactate, coalesce(l1.m_lactate, 0) m_lactate, l2.wbc, l2.platelet, coalesce(l2.m_wbc, 0) m_wbc,
           l3.creatinine, coalesce(l3.m_creat, 0) m_creat,
           coalesce(p.ne_dose, 0) ne_dose, coalesce(vt.invasive_vent, 0) invasive_vent,
           (c.culture_pos_h is not null and c.culture_pos_h <= {STEP_H} * g.k)::int culture_pos_known
    from grid g join cohort c using (stay_id)
    left join sofa_k s using (stay_id, k) left join vit_k v using (stay_id, k)
    left join lab_lactate l1 using (stay_id, k) left join lab_wbc l2 using (stay_id, k)
    left join lab_creat l3 using (stay_id, k) left join pressor_k p using (stay_id, k)
    left join vent_k vt using (stay_id, k)""")
    return n_cand, n_elig, n_cmo


def summarize(con):
    q = lambda s: con.sql(s).fetchall()[0]                                   # noqa: E731
    n, = q("select count(*) from cohort")
    log(f"\n== cohort: {n:,} decision points (one per ICU stay)")
    r = q("""select avg(age), avg(female), quantile_cont(icu_to_t0_h, [0.25,0.5,0.75]), avg(charlson),
                    avg(culture_pos), quantile_cont(culture_pos_h, [0.25,0.5,0.75])
             from cohort""")
    r2 = q("select avg((ne_dose > 0)::int) from panel where k = -1")
    log(f"   stratum: vasopressor at t0 {r2[0]:.1%}")
    log(f"   age {r[0]:.1f}, female {r[1]:.1%}, ICU-to-t0 h q25/50/75 {[round(x, 1) for x in r[2]]}, "
        f"Charlson {r[3]:.1f}, blood culture positive {r[4]:.1%}, positive result h {[round(x, 1) for x in r[5]] if r[5] else None}")
    r = q(f"""select avg(coalesce(abx_h <= 1, false)::int), avg(coalesce(abx_h <= 3, false)::int),
                     avg(coalesce(abx_h <= 6, false)::int), avg(coalesce(abx_h <= 24, false)::int),
                     avg(coalesce(abx_h <= 48, false)::int), avg((abx_h is null or abx_h > 72)::int)
              from cohort""")
    log("   antibiotic start within 1/3/6/24/48 h: " + " / ".join(f"{x:.1%}" for x in r[:5]) + f"; none by 72 h {r[5]:.1%}")
    r = q("""select avg(coalesce(death_h <= 48, false)::int), avg(coalesce(death_h <= 24 * 30, false)::int),
                    avg(coalesce(icu_out_h <= 48, false)::int), avg(coalesce(icu_out_h <= 24, false)::int) from cohort""")
    log(f"   death within 48 h {r[0]:.1%}, within 30 d {r[1]:.1%}; ICU discharge within 24 h {r[3]:.1%}, 48 h {r[2]:.1%}")
    # shock at t0: vasopressor in the step just before t0
    r = q("""select avg((ne_dose > 0)::int), avg(invasive_vent), quantile_cont(sofa24, [0.25,0.5,0.75])
             from panel where k = -1""")
    log(f"   at t0 (step -1): vasopressor {r[0]:.1%}, invasive ventilation {r[1]:.1%}, SOFA(24h) q25/50/75 {[round(x, 1) for x in r[2]]}")
    log("\n== panel: missingness by window (share of steps with no value), alive & in-ICU steps")
    cols = ["sofa24", "hr", "mbp", "temp_max", "lactate", "wbc", "creatinine"]
    for lo, hi, lab in ((-PRE, 0, "pre t0"), (0, K, "post t0")):
        r = q(f"select count(*), {', '.join(f'avg(({c} is null)::int)' for c in cols)} from panel "
              f"where k >= {lo} and k < {hi} and alive = 1 and in_icu = 1")
        log(f"   {lab:8s} steps {r[0]:,}: " + ", ".join(f"{c} {v:.0%}" for c, v in zip(cols, r[1:])))
    r = q("select avg(m_lactate), avg(m_wbc), avg(m_creat) from panel where k >= 0 and alive = 1 and in_icu = 1")
    log(f"   measured in a post-t0 step: lactate {r[0]:.0%}, WBC {r[1]:.0%}, creatinine {r[2]:.0%}")
    r = q(f"select avg(in_icu), avg(alive) from panel where k = {K - 1}")
    log(f"   at the last step (k={K - 1}): in ICU {r[0]:.1%}, alive {r[1]:.1%}")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect(read_only=True)
    try:
        n_cand, n_elig, n_cmo = build(con)
        log(f"ICU stays with a blood culture >= 6 h after admission: {n_cand:,}; "
            f"no antibiotic in prior 48 h: {n_elig:,}; excluded comfort-measures-only: {suppress(n_cmo)}")
        con.execute(f"copy cohort to '{OUT / 'cohort.parquet'}' (format parquet)")
        con.execute(f"copy (select * from panel order by stay_id, k) to '{OUT / 'panel.parquet'}' (format parquet)")
        summarize(con)
    except Exception as err:                                               # noqa: BLE001
        log("ERROR " + sanitize(err))
        raise SystemExit(1)
    log(f"\n({time.time() - t0:.0f}s) written to {OUT}")


if __name__ == "__main__":
    main()
