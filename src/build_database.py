import csv
import sqlite3
from pathlib import Path
from typing import Iterable

from .config import DB_DIR, DB_PATH, EVAL_CASES_CSV, PRODUCTS_CSV


PRODUCT_COLUMNS = [
    "sku_id",
    "title",
    "category",
    "brand",
    "price",
    "member_price",
    "inventory",
    "audience",
    "description",
    "attributes",
    "tags",
    "image_path",
    "image_caption",
    "review_summary",
]

EVAL_COLUMNS = [
    "case_id",
    "query",
    "query_type",
    "expected_tool",
    "expected_sku",
    "answer_points",
    "risk_type",
]


def read_csv(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def create_database(db_path: Path = DB_PATH) -> None:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS products")
    cur.execute("DROP TABLE IF EXISTS eval_cases")

    cur.execute(
        """
        CREATE TABLE products (
            sku_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            category TEXT,
            brand TEXT,
            price REAL,
            member_price REAL,
            inventory TEXT,
            audience TEXT,
            description TEXT,
            attributes TEXT,
            tags TEXT,
            image_path TEXT,
            image_caption TEXT,
            review_summary TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE eval_cases (
            case_id TEXT PRIMARY KEY,
            query TEXT NOT NULL,
            query_type TEXT,
            expected_tool TEXT,
            expected_sku TEXT,
            answer_points TEXT,
            risk_type TEXT
        )
        """
    )

    product_rows = list(read_csv(PRODUCTS_CSV))
    eval_rows = list(read_csv(EVAL_CASES_CSV))

    cur.executemany(
        f"""
        INSERT INTO products ({",".join(PRODUCT_COLUMNS)})
        VALUES ({",".join(["?"] * len(PRODUCT_COLUMNS))})
        """,
        [[row.get(col, "") for col in PRODUCT_COLUMNS] for row in product_rows],
    )
    cur.executemany(
        f"""
        INSERT INTO eval_cases ({",".join(EVAL_COLUMNS)})
        VALUES ({",".join(["?"] * len(EVAL_COLUMNS))})
        """,
        [[row.get(col, "") for col in EVAL_COLUMNS] for row in eval_rows],
    )

    cur.execute("CREATE INDEX idx_products_category ON products(category)")
    cur.execute("CREATE INDEX idx_products_inventory ON products(inventory)")
    cur.execute("CREATE INDEX idx_products_price ON products(member_price)")
    conn.commit()
    conn.close()

    print(f"Built database: {db_path}")
    print(f"Products: {len(product_rows)}")
    print(f"Eval cases: {len(eval_rows)}")


def main() -> None:
    create_database()


if __name__ == "__main__":
    main()

