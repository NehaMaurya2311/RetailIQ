"""Local database lifecycle."""
from pathlib import Path

import duckdb
import pandas as pd

DB = Path("data/retailiq.duckdb")


def initialize(lines: pd.DataFrame, calendar: pd.DataFrame, path: Path = DB) -> None:
    """Replace the two audited tables atomically."""
    with duckdb.connect(str(path)) as con:
        con.register("source_lines", lines)
        con.register("source_dates", calendar)
        con.execute("BEGIN")
        con.execute("CREATE OR REPLACE TABLE orders AS SELECT * FROM source_lines")
        con.execute("CREATE OR REPLACE TABLE calendar AS SELECT * FROM source_dates")
        con.execute("COMMIT")


def reader(path: Path = DB) -> duckdb.DuckDBPyConnection:
    """Open an existing database for analysis."""
    return duckdb.connect(str(path), read_only=True)
