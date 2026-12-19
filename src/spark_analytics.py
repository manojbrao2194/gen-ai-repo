"""Analyze synthetic e-commerce data with PySpark."""

import logging
from pathlib import Path
from typing import Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import (
    CUSTOMER_FILE,
    ORDER_FILE,
    PROCESSED_DATA_DIR,
    PRODUCT_FILE,
    RAW_DATA_DIR,
)

LOGGER = logging.getLogger(__name__)


def create_spark_session(app_name: str = "EcommerceDataPipeline") -> SparkSession:
    """Create or retrieve the Spark session used by this pipeline."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def load_data(
    spark: SparkSession, input_dir: Path = RAW_DATA_DIR
) -> Dict[str, DataFrame]:
    """Load Parquet datasets when present, otherwise read the generated CSV files."""
    input_dir = Path(input_dir)
    csv_files = {
        "customers": input_dir / CUSTOMER_FILE,
        "products": input_dir / PRODUCT_FILE,
        "orders": input_dir / ORDER_FILE,
    }
    source_files = {
        name: (
            csv_path.with_suffix(".parquet")
            if csv_path.with_suffix(".parquet").is_file()
            else csv_path
        )
        for name, csv_path in csv_files.items()
    }
    missing_files = [
        str(path) for path in source_files.values() if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Missing generated data file(s): " + ", ".join(missing_files)
        )

    return {
        name: (
            spark.read.parquet(str(path))
            if path.suffix == ".parquet"
            else spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(path))
        )
        for name, path in source_files.items()
    }


def build_analytics(datasets: Dict[str, DataFrame]) -> Dict[str, DataFrame]:
    """Build category, monthly, product, and customer sales summaries."""
    orders = datasets["orders"]
    products = datasets["products"]
    customers = datasets["customers"]

    completed_orders = (
        orders.filter(F.col("status") == "completed")
        .withColumn(
            "revenue",
            F.round(F.col("quantity") * F.col("unit_price"), 2),
        )
    )
    order_products = completed_orders.join(products, "product_id", "inner")
    order_customers = completed_orders.join(customers, "customer_id", "inner")

    return {
        "sales_by_category": order_products.groupBy("category")
        .agg(
            F.sum("revenue").alias("total_revenue"),
            F.sum("quantity").alias("units_sold"),
            F.countDistinct("order_id").alias("order_count"),
        )
        .orderBy(F.desc("total_revenue")),
        "monthly_sales": completed_orders.withColumn(
            "month", F.date_format(F.to_date("order_date"), "yyyy-MM")
        )
        .groupBy("month")
        .agg(
            F.sum("revenue").alias("total_revenue"),
            F.countDistinct("order_id").alias("order_count"),
        )
        .orderBy("month"),
        "top_products": order_products.groupBy("product_id", "product_name", "category")
        .agg(
            F.sum("revenue").alias("total_revenue"),
            F.sum("quantity").alias("units_sold"),
        )
        .orderBy(F.desc("total_revenue"))
        .limit(10),
        "top_customers": order_customers.groupBy(
            "customer_id", "first_name", "last_name", "email"
        )
        .agg(
            F.sum("revenue").alias("total_spend"),
            F.countDistinct("order_id").alias("order_count"),
        )
        .orderBy(F.desc("total_spend"))
        .limit(10),
    }


class SalesAnalytics:
    """Expose the customer, category, and monthly sales summaries."""

    def __init__(
        self, customers: DataFrame, products: DataFrame, orders: DataFrame
    ) -> None:
        self._results = build_analytics(
            {"customers": customers, "products": products, "orders": orders}
        )

    def top_customers(self) -> DataFrame:
        """Return the ten customers with the highest completed-order spend."""
        return self._results["top_customers"]

    def sales_by_category(self) -> DataFrame:
        """Return completed-order sales grouped by product category."""
        return self._results["sales_by_category"]

    def monthly_trends(self) -> DataFrame:
        """Return completed-order revenue and counts grouped by month."""
        return self._results["monthly_sales"]


def write_analytics(
    results: Dict[str, DataFrame], output_dir: Path = PROCESSED_DATA_DIR
) -> None:
    """Write each analytics DataFrame as a Spark CSV output directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, dataframe in results.items():
        destination = output_dir / name
        dataframe.write.mode("overwrite").option("header", True).csv(str(destination))
        LOGGER.info("Wrote %s to %s", name, destination)


def main() -> None:
    """Run the complete Spark analytics workflow."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    spark = create_spark_session()
    try:
        datasets = load_data(spark)
        results = build_analytics(datasets)
        write_analytics(results)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
