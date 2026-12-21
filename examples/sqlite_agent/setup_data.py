"""Generate the demo database + task set (idempotent)."""

import json
import random
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent
DB_PATH = HERE / "shop.sqlite"
TASKS_PATH = HERE / "tasks.jsonl"


def build_db(db_path: Path) -> None:
    random.seed(42)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY, name TEXT, city TEXT, signup_year INTEGER
        );
        CREATE TABLE products (
            id INTEGER PRIMARY KEY, name TEXT, category TEXT,
            price REAL, stock INTEGER
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER,
            quantity INTEGER, order_date TEXT
        );
        """
    )
    cities = ["Berlin", "Munich", "Hamburg", "Cologne", "Vienna"]
    categories = ["electronics", "books", "toys", "kitchen"]

    customers = [
        (i, f"customer_{i}", random.choice(cities), random.randint(2019, 2024))
        for i in range(1, 41)
    ]
    products = [
        (
            i,
            f"product_{i}",
            random.choice(categories),
            round(random.uniform(5, 500), 2),
            random.randint(0, 100),
        )
        for i in range(1, 31)
    ]
    orders = [
        (i, random.randint(1, 40), random.randint(1, 30), random.randint(1, 5),
         f"202{random.randint(3, 5)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}")
        for i in range(1, 121)
    ]
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
    conn.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    conn.commit()
    conn.close()


def q(conn: sqlite3.Connection, sql: str) -> str:
    rows = conn.execute(sql).fetchall()
    return "\n".join("|".join(str(c) for c in row) for row in rows)


def build_tasks(db_path: Path, out: Path) -> None:
    conn = sqlite3.connect(db_path)
    tasks: list[dict] = []

    def add(tid: str, question: str, sql: str):
        tasks.append(
            {
                "id": tid,
                "input": question,
                "ground_truth": q(conn, sql),
                "metadata": {"db_path": str(db_path), "ground_truth_sql": sql},
            }
        )

    # --- single-table basics ---
    add("t01", "How many customers are in the database?", "SELECT COUNT(*) FROM customers")
    add("t02", "How many products are in the database?", "SELECT COUNT(*) FROM products")
    add("t03", "How many orders are in the database?", "SELECT COUNT(*) FROM orders")
    add("t04", "How many customers signed up in 2022?",
        "SELECT COUNT(*) FROM customers WHERE signup_year = 2022")
    add("t05", "List the names of all customers from Berlin (one per line, name only).",
        "SELECT name FROM customers WHERE city = 'Berlin'")
    add("t06", "What is the name of customer with id 7?", "SELECT name FROM customers WHERE id = 7")
    add("t07", "How many products are in the electronics category?",
        "SELECT COUNT(*) FROM products WHERE category = 'electronics'")
    add("t08", "What is the price of product 5?", "SELECT price FROM products WHERE id = 5")
    add("t09", "How many products have zero stock?",
        "SELECT COUNT(*) FROM products WHERE stock = 0")
    add("t10", "List the distinct cities of customers, one per line.",
        "SELECT DISTINCT city FROM customers ORDER BY city")

    # --- aggregates ---
    add("t11", "What is the average price of all products? (raw value)",
        "SELECT AVG(price) FROM products")
    add("t12", "What is the total quantity across all orders?",
        "SELECT SUM(quantity) FROM orders")
    add("t13", "What is the highest product price?", "SELECT MAX(price) FROM products")
    add("t14", "What is the name of the most expensive product? (name only)",
        "SELECT name FROM products ORDER BY price DESC LIMIT 1")
    add("t15", "How many customers are from Munich?",
        "SELECT COUNT(*) FROM customers WHERE city = 'Munich'")

    # --- joins (multi-step, error-prone for small models) ---
    add("t16", "What is the name of the customer who placed order 1? (name only)",
        "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id WHERE o.id = 1")
    add("t17", "What is the name of the product in order 1? (name only)",
        "SELECT p.name FROM products p JOIN orders o ON o.product_id = p.id WHERE o.id = 1")
    add("t18", "How many orders did customer 3 place?",
        "SELECT COUNT(*) FROM orders WHERE customer_id = 3")
    add("t19", "Which customer placed the most orders? (customer name only)",
        "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id "
        "GROUP BY c.id ORDER BY COUNT(*) DESC LIMIT 1")
    add("t20", "How many orders were placed for products in the books category?",
        "SELECT COUNT(*) FROM orders o JOIN products p ON o.product_id = p.id "
        "WHERE p.category = 'books'")

    conn.close()
    lines = [json.dumps(t, ensure_ascii=False) for t in tasks]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    build_db(DB_PATH)
    build_tasks(DB_PATH, TASKS_PATH)
    print(f"db: {DB_PATH}")
    print(f"tasks: {TASKS_PATH} ({len(TASKS_PATH.read_text(encoding='utf-8').splitlines())} tasks)")


if __name__ == "__main__":
    main()
