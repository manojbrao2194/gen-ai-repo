"""Tests for synthetic e-commerce data generation."""

import csv
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock

import pandas as pd

from main import run_pipeline
from src.data_generator import SyntheticDataGenerator, generate_data
from src.spark_analytics import load_data


def _read_csv(path: Path) -> List[Dict[str, str]]:
    """Read a CSV file into a list of dictionaries."""
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


class GenerateDataTests(unittest.TestCase):
    """Validate generated file contents and relationships."""

    def test_generates_requested_rows_and_valid_references(self) -> None:
        """All generated order references must point to generated records."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = generate_data(
                output_dir=Path(temporary_directory),
                customer_count=3,
                product_count=2,
                order_count=8,
                seed=7,
            )

            customers = _read_csv(paths["customers"])
            products = _read_csv(paths["products"])
            orders = _read_csv(paths["orders"])
            customer_ids = {row["customer_id"] for row in customers}
            product_prices = {
                row["product_id"]: row["price"] for row in products
            }

            self.assertEqual(len(customers), 3)
            self.assertEqual(len(products), 2)
            self.assertEqual(len(orders), 8)
            self.assertTrue(all(row["customer_id"] in customer_ids for row in orders))
            self.assertTrue(
                all(
                    row["unit_price"] == product_prices[row["product_id"]]
                    for row in orders
                )
            )

    def test_rejects_invalid_dataset_sizes(self) -> None:
        """Customer and product datasets must not be empty."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(ValueError):
                generate_data(output_dir=Path(temporary_directory), customer_count=0)

    def test_dataframe_generator_enforces_schema_ranges_and_order_skew(self) -> None:
        """DataFrames include requested fields and the configured 80/20 split."""
        generator = SyntheticDataGenerator(
            customer_count=10,
            product_count=5,
            order_count=100,
            seed=13,
            batch_size=100,
            show_progress=False,
        )
        datasets = generator.generate_all()
        customers = datasets["customers"]
        products = datasets["products"]
        orders = datasets["orders"]

        self.assertEqual(len(customers), 10)
        self.assertTrue({"name", "email", "age", "country", "registration_date"}
                        .issubset(customers.columns))
        self.assertTrue(customers["age"].between(18, 90).all())
        self.assertEqual(len(products), 5)
        self.assertTrue(products["price"].between(10, 500).all())
        self.assertTrue(products["stock"].between(0, 1000).all())
        self.assertTrue(products["rating"].between(1, 5).all())
        self.assertEqual(len(orders), 100)
        self.assertTrue(orders["quantity"].between(1, 10).all())
        favored_customers = set(customers["customer_id"].iloc[:2])
        favored_orders = orders["customer_id"].isin(favored_customers).sum()
        self.assertEqual(favored_orders, 80)

    def test_pipeline_writes_parquet_datasets(self) -> None:
        """The runnable pipeline persists each generated DataFrame as Parquet."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = run_pipeline(
                customer_count=3,
                product_count=2,
                order_count=5,
                seed=11,
                output_dir=Path(temporary_directory),
                show_progress=False,
            )

            self.assertEqual(set(paths), {"customers", "products", "orders"})
            for name, path in paths.items():
                self.assertTrue(path.is_file())
                self.assertEqual(len(pd.read_parquet(path)), {
                    "customers": 3,
                    "products": 2,
                    "orders": 5,
                }[name])
            spark = MagicMock()
            loaded = load_data(spark, Path(temporary_directory))
            self.assertEqual(set(loaded), {"customers", "products", "orders"})
            self.assertEqual(spark.read.parquet.call_count, 3)


if __name__ == "__main__":
    unittest.main()
