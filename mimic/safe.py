"""Shared helpers for working with MIMIC-IV locally.

Rule for every script in this folder: individual-level records never go to
stdout/stderr. Scripts print only table names, row counts, timings and
aggregate statistics; error messages are sanitized before printing because
DuckDB conversion errors can echo raw CSV values.
"""
import os
import re
from pathlib import Path

import duckdb

DATA_DIR = Path(os.environ.get("MIMIC_RAW_DIR", "/mnt/host/mimic-iv-3.1"))          # raw csv.gz + parquet (9p host share)
PARQUET_DIR = DATA_DIR / "parquet"
# The host share is a 9p mount: a DuckDB database file written there was
# corrupted (checksum mismatch) on 2026-12-03, so the database and its spill
# directory live on the local ext4 disk. Parquet files are written once,
# sequentially, and verified by a full read.
LOCAL_DIR = Path(os.environ.get("MIMIC_WORK_DIR", Path.home() / "mimic"))
DB_PATH = LOCAL_DIR / "mimic4.duckdb"
TMP_DIR = LOCAL_DIR / "tmp"
MIMIC_CODE = Path(os.environ.get("MIMIC_CODE_DIR", Path.home() / "code" / "mimic-code" / "mimic-iv"))

# Small-cell suppression threshold for any count that is reported.
MIN_CELL = 10


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    con.execute("SET memory_limit='4GB'")
    con.execute("SET threads=6")
    con.execute(f"SET temp_directory='{TMP_DIR}'")
    con.execute("SET max_temp_directory_size='5GB'")
    con.execute("SET preserve_insertion_order=false")
    return con


_QUOTED = re.compile(r"'[^']*'")


def sanitize(err: BaseException, limit: int = 300) -> str:
    """First line only, cut anything that may echo a data row, mask literals."""
    msg = str(err).splitlines()[0] if str(err) else ""
    for marker in ("Original Line", "Line:", "line ", "Row:"):
        idx = msg.find(marker)
        if idx > 0:
            msg = msg[:idx]
    lowered = msg.lower()
    if any(k in lowered for k in ("conversion", "invalid input", "could not convert", "parser")):
        msg = _QUOTED.sub("'<redacted>'", msg)
    return f"{type(err).__name__}: {msg[:limit]}"


def suppress(n: int) -> str:
    """Report a count with small-cell suppression."""
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else f"{n:,}"
