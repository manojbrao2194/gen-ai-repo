"""Project paths and configurable synthetic-data defaults."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
PROCESSED_DATA_DIR = Path(
    os.getenv("PROCESSED_DATA_DIR", PROJECT_ROOT / "data" / "processed")
)

CUSTOMER_COUNT = int(os.getenv("CUSTOMER_COUNT", "100000"))
PRODUCT_COUNT = int(os.getenv("PRODUCT_COUNT", "10000"))
ORDER_COUNT = int(os.getenv("ORDER_COUNT", "1000000"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

CUSTOMER_FILE = "customers.csv"
PRODUCT_FILE = "products.csv"
ORDER_FILE = "orders.csv"
