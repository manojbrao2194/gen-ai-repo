"""Generate synthetic e-commerce data as pandas DataFrames or CSV files."""

import logging
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from faker import Faker
from tqdm.auto import tqdm

from src.config import (
    CUSTOMER_COUNT,
    CUSTOMER_FILE,
    ORDER_COUNT,
    ORDER_FILE,
    PRODUCT_COUNT,
    PRODUCT_FILE,
    RANDOM_SEED,
    RAW_DATA_DIR,
)

LOGGER = logging.getLogger(__name__)

PRODUCT_CATEGORIES = ["Electronics", "Clothing", "Home", "Sports", "Books"]
ORDER_STATUSES = ["completed", "completed", "completed", "shipped", "cancelled"]
CUSTOMER_COLUMNS = [
    "customer_id",
    "name",
    "first_name",
    "last_name",
    "email",
    "age",
    "city",
    "country",
    "registration_date",
    "signup_date",
]
PRODUCT_COLUMNS = [
    "product_id",
    "name",
    "product_name",
    "category",
    "price",
    "stock",
    "rating",
]
ORDER_COLUMNS = [
    "order_id",
    "customer_id",
    "product_id",
    "quantity",
    "order_date",
    "unit_price",
    "status",
]


class SyntheticDataGenerator:
    """Create reproducible synthetic e-commerce datasets.

    The default scale is 100,000 customers, 10,000 products, and 1,000,000
    orders. Orders are generated in batches to limit intermediate memory use.
    """

    def __init__(
        self,
        customer_count: int = 100_000,
        product_count: int = 10_000,
        order_count: int = 1_000_000,
        seed: int = RANDOM_SEED,
        batch_size: int = 100_000,
        show_progress: bool = True,
    ) -> None:
        """Initialize row counts, random generators, and progress settings."""
        if customer_count < 1 or product_count < 1 or order_count < 0:
            raise ValueError(
                "customer_count and product_count must be positive; "
                "order_count must be non-negative"
            )
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.customer_count = customer_count
        self.product_count = product_count
        self.order_count = order_count
        self.batch_size = batch_size
        self.show_progress = show_progress
        self.rng = np.random.default_rng(seed)
        self.fake = Faker()
        self.fake.seed_instance(seed)
        self.customers: Optional[pd.DataFrame] = None
        self.products: Optional[pd.DataFrame] = None

    def generate_customers(self) -> pd.DataFrame:
        """Generate customer profiles with normally distributed ages."""
        profiles = [
            (
                self.fake.first_name(),
                self.fake.last_name(),
                self.fake.email(),
                self.fake.city(),
                self.fake.country(),
            )
            for _ in tqdm(
                range(self.customer_count),
                desc="Generating customers",
                unit="customer",
                disable=not self.show_progress,
            )
        ]
        first_names, last_names, emails, cities, countries = zip(*profiles)
        today = date.today()
        registration_start = np.datetime64(today - timedelta(days=365 * 5), "D")
        registration_dates = registration_start + self.rng.integers(
            0, 365 * 5 + 1, self.customer_count
        ).astype("timedelta64[D]")
        age_values = np.rint(
            self.rng.normal(loc=35, scale=12, size=self.customer_count)
        ).clip(18, 90).astype(int)
        names = [
            f"{first_name} {last_name}"
            for first_name, last_name in zip(first_names, last_names)
        ]

        self.customers = pd.DataFrame(
            {
                "customer_id": [
                    f"CUST-{index:06d}"
                    for index in range(1, self.customer_count + 1)
                ],
                "name": names,
                "first_name": first_names,
                "last_name": last_names,
                "email": emails,
                "age": age_values,
                "city": cities,
                "country": countries,
                "registration_date": registration_dates,
                "signup_date": registration_dates,
            },
            columns=CUSTOMER_COLUMNS,
        )
        LOGGER.info("Generated %d customer records", len(self.customers))
        return self.customers

    def generate_products(self) -> pd.DataFrame:
        """Generate products with prices, stock levels, and ratings."""
        product_names = [
            self.fake.catch_phrase()
            for _ in tqdm(
                range(self.product_count),
                desc="Generating products",
                unit="product",
                disable=not self.show_progress,
            )
        ]
        self.products = pd.DataFrame(
            {
                "product_id": [
                    f"PROD-{index:05d}"
                    for index in range(1, self.product_count + 1)
                ],
                "name": product_names,
                "product_name": product_names,
                "category": self.rng.choice(
                    PRODUCT_CATEGORIES, size=self.product_count
                ),
                "price": np.round(
                    self.rng.uniform(10.0, 500.0, self.product_count), 2
                ),
                "stock": self.rng.integers(0, 1001, self.product_count),
                "rating": np.round(
                    self.rng.uniform(1.0, 5.0, self.product_count), 1
                ),
            },
            columns=PRODUCT_COLUMNS,
        )
        LOGGER.info("Generated %d product records", len(self.products))
        return self.products

    def generate_orders(
        self,
        customers: Optional[pd.DataFrame] = None,
        products: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Generate orders where 20% of customers receive 80% of orders."""
        customers = customers if customers is not None else self.customers
        products = products if products is not None else self.products
        if customers is None:
            customers = self.generate_customers()
        if products is None:
            products = self.generate_products()
        if customers.empty or products.empty:
            raise ValueError("customers and products must contain at least one row")

        customer_ids = customers["customer_id"].to_numpy()
        product_ids = products["product_id"].to_numpy()
        product_prices = products["price"].to_numpy()
        preferred_count = max(1, math.ceil(len(customer_ids) * 0.2))
        preferred_customers = customer_ids[:preferred_count]
        other_customers = customer_ids[preferred_count:]
        preferred_weights = self.rng.pareto(1.16, size=len(preferred_customers)) + 1
        preferred_probabilities = preferred_weights / preferred_weights.sum()
        other_probabilities = None
        if len(other_customers) > 0:
            other_weights = self.rng.pareto(1.16, size=len(other_customers)) + 1
            other_probabilities = other_weights / other_weights.sum()
        today = np.datetime64(date.today(), "D")
        earliest_order = today - np.timedelta64(365, "D")
        batches: List[pd.DataFrame] = []

        batch_starts = range(0, self.order_count, self.batch_size)
        for batch_start in tqdm(
            batch_starts,
            total=math.ceil(self.order_count / self.batch_size),
            desc="Generating orders",
            unit="batch",
            disable=not self.show_progress,
        ):
            batch_count = min(self.batch_size, self.order_count - batch_start)
            preferred_order_count = (
                batch_count
                if len(other_customers) == 0
                else int(round(batch_count * 0.8))
            )
            customer_choices = self.rng.choice(
                preferred_customers,
                size=preferred_order_count,
                p=preferred_probabilities,
            )
            if batch_count > preferred_order_count:
                customer_choices = np.concatenate(
                    (
                        customer_choices,
                        self.rng.choice(
                            other_customers,
                            size=batch_count - preferred_order_count,
                            p=other_probabilities,
                        ),
                    )
                )
            self.rng.shuffle(customer_choices)
            product_indices = self.rng.integers(0, len(product_ids), batch_count)
            order_dates = earliest_order + self.rng.integers(
                0, 366, batch_count
            ).astype("timedelta64[D]")
            batches.append(
                pd.DataFrame(
                    {
                        "order_id": [
                            f"ORD-{index:07d}"
                            for index in range(
                                batch_start + 1, batch_start + batch_count + 1
                            )
                        ],
                        "customer_id": customer_choices,
                        "product_id": product_ids[product_indices],
                        "quantity": self.rng.integers(1, 11, batch_count),
                        "order_date": order_dates,
                        "unit_price": product_prices[product_indices],
                        "status": self.rng.choice(
                            ORDER_STATUSES, size=batch_count
                        ),
                    },
                    columns=ORDER_COLUMNS,
                )
            )

        orders = (
            pd.concat(batches, ignore_index=True)
            if batches
            else pd.DataFrame(columns=ORDER_COLUMNS)
        )
        LOGGER.info("Generated %d order records", len(orders))
        return orders

    def generate_all(self) -> Dict[str, pd.DataFrame]:
        """Generate and return all three datasets as pandas DataFrames."""
        customers = self.generate_customers()
        products = self.generate_products()
        orders = self.generate_orders(customers, products)
        return {"customers": customers, "products": products, "orders": orders}


def generate_data(
    output_dir: Path = RAW_DATA_DIR,
    customer_count: int = CUSTOMER_COUNT,
    product_count: int = PRODUCT_COUNT,
    order_count: int = ORDER_COUNT,
    seed: int = RANDOM_SEED,
) -> Dict[str, Path]:
    """Generate configured datasets and write them as CSV files."""
    generator = SyntheticDataGenerator(
        customer_count=customer_count,
        product_count=product_count,
        order_count=order_count,
        seed=seed,
    )
    datasets = generator.generate_all()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = {
        "customers": CUSTOMER_FILE,
        "products": PRODUCT_FILE,
        "orders": ORDER_FILE,
    }
    paths = {name: output_dir / filename for name, filename in filenames.items()}
    for name, dataframe in datasets.items():
        dataframe.to_csv(paths[name], index=False)
        LOGGER.info("Wrote %s rows to %s", len(dataframe), paths[name])
    return paths


def main() -> None:
    """Generate configured datasets and report their locations."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    generate_data()


if __name__ == "__main__":
    main()
