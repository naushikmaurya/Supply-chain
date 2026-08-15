"""
Stage 1: Database layer — schema definition + ETL (CSV -> SQLite).

Mirrors the db.py switching-layer pattern from the event-study engine:
a thin abstraction so the same code could point at Postgres in production
by swapping the connection string, while SQLite is used for local dev/demo.
"""

import sqlite3
from pathlib import Path
import pandas as pd

DB_DIR = Path(__file__).resolve().parent.parent / "db"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_DIR.mkdir(exist_ok=True)
DB_PATH = DB_DIR / "inventory_risk.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS warehouses (
    warehouse_id      TEXT PRIMARY KEY,
    warehouse_name    TEXT NOT NULL,
    city               TEXT,
    capacity_units      INTEGER,
    avg_daily_orders    INTEGER
);

CREATE TABLE IF NOT EXISTS skus (
    sku_id                  TEXT PRIMARY KEY,
    category                TEXT NOT NULL,
    perishable              INTEGER NOT NULL,
    unit_cost               REAL NOT NULL,
    margin_pct              REAL NOT NULL,
    base_daily_demand       REAL NOT NULL,
    demand_cv               REAL NOT NULL,
    lead_time_mean_days     REAL NOT NULL,
    lead_time_std_days      REAL NOT NULL,
    shelf_life_days         INTEGER NOT NULL,
    holding_cost_pct_per_year REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sales (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    order_date    TEXT NOT NULL,
    warehouse_id  TEXT NOT NULL REFERENCES warehouses(warehouse_id),
    sku_id        TEXT NOT NULL REFERENCES skus(sku_id),
    units_sold    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS inventory (
    warehouse_id     TEXT NOT NULL REFERENCES warehouses(warehouse_id),
    sku_id           TEXT NOT NULL REFERENCES skus(sku_id),
    quantity_on_hand REAL NOT NULL,
    reorder_point    REAL NOT NULL,
    safety_stock     REAL NOT NULL,
    PRIMARY KEY (warehouse_id, sku_id)
);

CREATE INDEX IF NOT EXISTS idx_sales_sku_wh ON sales(sku_id, warehouse_id);
CREATE INDEX IF NOT EXISTS idx_sales_date ON sales(order_date);
"""


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def load_csvs(conn: sqlite3.Connection) -> None:
    warehouses = pd.read_csv(DATA_DIR / "warehouses.csv")
    skus = pd.read_csv(DATA_DIR / "skus.csv")
    sales = pd.read_csv(DATA_DIR / "sales.csv")
    inventory = pd.read_csv(DATA_DIR / "inventory.csv")

    skus["perishable"] = skus["perishable"].astype(int)

    warehouses.to_sql("warehouses", conn, if_exists="append", index=False)
    skus.to_sql("skus", conn, if_exists="append", index=False)
    sales.to_sql("sales", conn, if_exists="append", index=False)
    inventory.to_sql("inventory", conn, if_exists="append", index=False)
    conn.commit()


def validate(conn: sqlite3.Connection) -> None:
    """Basic data-quality checks — fail loudly rather than silently propagate bad data."""
    checks = {
        "negative_units_sold": "SELECT COUNT(*) FROM sales WHERE units_sold < 0",
        "orphan_sales_sku": """SELECT COUNT(*) FROM sales s
                                LEFT JOIN skus k ON s.sku_id = k.sku_id
                                WHERE k.sku_id IS NULL""",
        "orphan_inventory_sku": """SELECT COUNT(*) FROM inventory i
                                    LEFT JOIN skus k ON i.sku_id = k.sku_id
                                    WHERE k.sku_id IS NULL""",
        "null_lead_times": "SELECT COUNT(*) FROM skus WHERE lead_time_mean_days IS NULL",
    }
    problems = []
    for name, query in checks.items():
        count = conn.execute(query).fetchone()[0]
        if count > 0:
            problems.append(f"{name}: {count}")
    if problems:
        raise ValueError("Data validation failed:\n" + "\n".join(problems))
    print("Data validation passed: no orphan keys, no negative sales, no null lead times.")


def build_database(fresh: bool = True) -> None:
    if fresh and DB_PATH.exists():
        DB_PATH.unlink()
    conn = get_connection()
    init_schema(conn)
    load_csvs(conn)
    validate(conn)

    counts = {}
    for t in ["warehouses", "skus", "sales", "inventory"]:
        counts[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    print("\nRow counts:")
    for t, c in counts.items():
        print(f"  {t:12s} {c:,}")
    conn.close()


if __name__ == "__main__":
    build_database()
