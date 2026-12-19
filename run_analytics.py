"""Display the main sales analytics and report their execution times."""

import os
from pathlib import Path
from time import perf_counter
from typing import Callable

from pyspark.sql import DataFrame

from src.config import RAW_DATA_DIR
from src.spark_analytics import SalesAnalytics, create_spark_session


def configure_java_home() -> None:
    """Use a Homebrew OpenJDK 17 installation when JAVA_HOME is not set."""
    if os.environ.get("JAVA_HOME"):
        return

    for java_home in (
        Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
        Path("/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
    ):
        if (java_home / "bin" / "java").is_file():
            os.environ["JAVA_HOME"] = str(java_home)
            return


def show_timed(label: str, operation: Callable[[], DataFrame]) -> None:
    """Run an analytics operation, display its result, and report elapsed time."""
    started_at = perf_counter()
    result = operation()
    result.show()
    print(f"{label} execution time: {perf_counter() - started_at:.2f} seconds")


def main() -> None:
    """Load the Parquet datasets and display each requested sales summary."""
    configure_java_home()
    spark = create_spark_session("SalesAnalytics")
    try:
        datasets = {
            name: spark.read.parquet(str(RAW_DATA_DIR / f"{name}.parquet"))
            for name in ("customers", "products", "orders")
        }
        analytics = SalesAnalytics(
            customers=datasets["customers"],
            products=datasets["products"],
            orders=datasets["orders"],
        )

        show_timed("Top customers", analytics.top_customers)
        show_timed("Sales by category", analytics.sales_by_category)
        show_timed("Monthly trends", analytics.monthly_trends)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
