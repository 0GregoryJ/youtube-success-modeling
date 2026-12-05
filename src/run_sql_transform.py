"""
Defines 'run_sql_transform()' function that expects 3 tables from load_tables to exist.

Creates video_analytics final table.
"""

from pathlib import Path
import duckdb

# Resolve paths relative to the current script
ROOT_DIR = Path(__file__).resolve().parent.parent
duckdb_database_path = ROOT_DIR / "data" / "analytics.duckdb"
sql_path = ROOT_DIR / "sql" / "create_analytics_table.sql"

# Read the SQL file
sql_script = sql_path.read_text(encoding="utf-8")

def run_sql_transform():
    with duckdb.connect(duckdb_database_path) as con:
        con.execute(sql_script)

    print("Created final video_analytics table.")