"""Build MIMIC-IV v3.1 for analysis and derive the official mimic-code concepts.

Adapted from mimic-code/mimic-iv/buildmimic/duckdb/build_mimic.sh (commit
e3e0310). Differences, both forced by this machine:
  * only the DuckDB Python package is installed (no CLI), so the steps run in
    Python and duckdb.sql's `.read` lines are executed one by one;
  * the raw data sit on a 9p host share that is reliable for reading (the
    official SHA256 checks and a full load matching all v3.1 row counts both
    passed) but not for writing: a DuckDB database file written there was
    corrupted and a Parquet file came out with the wrong size. Raw tables are
    therefore exposed as views that read the official .csv.gz files directly
    (typed with the official create.sql schema), and only the mimiciv_derived
    concept tables are materialized, in a small DuckDB file on the local disk.

Steps are recorded in a progress table, so a rerun resumes where it stopped.
Output: table names, row counts, timings and sanitized errors only.
"""
import re
import sys
import time

from safe import DATA_DIR, LOCAL_DIR, MIMIC_CODE, connect, sanitize

PROGRESS = "mimiciv_build_progress"
POSTGRES_DIR = MIMIC_CODE / "buildmimic" / "postgres"
CONCEPTS_DIR = MIMIC_CODE / "concepts_duckdb"

# raw tables referenced by concepts_duckdb, plus small dictionaries
TABLES = {
    "hosp": ["admissions", "patients", "diagnoses_icd", "labevents", "prescriptions", "services",
             "microbiologyevents", "poe", "poe_detail", "d_labitems", "d_icd_diagnoses", "transfers"],
    "icu": ["icustays", "chartevents", "inputevents", "outputevents", "procedureevents", "d_items"],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def schema_columns() -> dict[str, list[tuple[str, str]]]:
    """Column names and types per table from the official create.sql."""
    sql = (POSTGRES_DIR / "create.sql").read_text()
    sql = re.sub(r"TIMESTAMP\([0-9]+\)", "TIMESTAMP", sql)
    out = {}
    for m in re.finditer(r"CREATE TABLE (mimiciv_\w+\.\w+)\s*\((.*?)\);", sql, re.S):
        cols = []
        for line in m.group(2).splitlines():
            line = line.strip().rstrip(",")
            if not line or line.startswith("--"):
                continue
            name, rest = line.split(None, 1)
            typ = re.sub(r"\s+NOT NULL", "", rest, flags=re.I).strip()
            cols.append((name, typ))
        out[m.group(1)] = cols
    return out


def expected_counts() -> dict[str, int]:
    sql = (POSTGRES_DIR / "validate.sql").read_text()
    return {t: int(n) for t, n in re.findall(r"SELECT '(\w+)' AS tbl,\s+(\d+) AS row_count", sql)}



def create_views(con, cols: dict) -> None:
    for module, tables in TABLES.items():
        con.execute(f"CREATE SCHEMA IF NOT EXISTS mimiciv_{module}")
        for t in tables:
            src = DATA_DIR / module / f"{t}.csv.gz"
            spec = ", ".join(f"'{c}': '{ty}'" for c, ty in cols[f"mimiciv_{module}.{t}"])
            con.execute(f"CREATE OR REPLACE VIEW mimiciv_{module}.{t} AS SELECT * FROM read_csv('{src}', "
                        f"header=true, delim=',', quote='\"', escape='\"', auto_detect=false, columns={{{spec}}})")
    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_derived")


def check_small_tables(con, expected: dict) -> None:
    """Row counts of the smaller views against the official v3.1 numbers."""
    for module, tables in TABLES.items():
        for t in tables:
            if t in ("chartevents", "labevents", "poe"):
                continue  # verified in the first full load on 2026-12-03; skip the long scans
            n = con.execute(f"SELECT count(*) FROM mimiciv_{module}.{t}").fetchone()[0]
            exp = expected.get(t)
            log(f"   {module}.{t}: {n:,} rows {'PASSED' if n == exp else f'FAILED (expected {exp})'}")
            if exp is not None and n != exp:
                raise RuntimeError(f"row count mismatch for {module}.{t}")


def concept_files() -> list[str]:
    return [line.split(maxsplit=1)[1] for line in (CONCEPTS_DIR / "duckdb.sql").read_text().splitlines()
            if line.strip().startswith(".read ")]


def make_concepts(con) -> None:
    for rel in concept_files():
        step = f"concept:{rel}"
        if con.execute(f"SELECT count(*) FROM {PROGRESS} WHERE step = ?", [step]).fetchone()[0]:
            log(f"   {rel}: already done, skipping")
            continue
        t0 = time.time()
        con.execute((CONCEPTS_DIR / rel).read_text())
        con.execute("CHECKPOINT")
        con.execute(f"INSERT INTO {PROGRESS} (step) VALUES (?)", [step])
        log(f"   {rel}: done in {time.time() - t0:.0f}s")


def main() -> int:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    con = connect()
    con.execute(f"CREATE TABLE IF NOT EXISTS {PROGRESS} (step TEXT PRIMARY KEY, completed_at TIMESTAMPTZ DEFAULT now())")
    log(f"DuckDB {con.execute('SELECT version()').fetchone()[0]}")
    try:
        log("== views over the official csv.gz files")
        create_views(con, schema_columns())
        log("== row-count check")
        check_small_tables(con, expected_counts())
        log("== concepts")
        make_concepts(con)
    except Exception as e:  # never echo raw rows
        log(f"ERROR {sanitize(e)}")
        return 1
    finally:
        con.close()
    log("BUILD COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
