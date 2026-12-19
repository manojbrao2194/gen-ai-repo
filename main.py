"""Generate synthetic datasets and write them as Parquet files."""

import logging
from pathlib import Path
from time import perf_counter
from typing import Dict

import pandas as pd

from src import config
from src.data_generator import SyntheticDataGenerator

LOGGER = logging.getLogger(__name__)


def run_pipeline(
    customer_count: int = config.CUSTOMER_COUNT,
    product_count: int = config.PRODUCT_COUNT,
    order_count: int = config.ORDER_COUNT,
    seed: int = config.RANDOM_SEED,
    output_dir: Path = config.RAW_DATA_DIR,
    show_progress: bool = True,
) -> Dict[str, Path]:
    """Generate configured DataFrames, persist Parquet files, and report sizes."""
    generation_started = perf_counter()
    generator = SyntheticDataGenerator(
        customer_count=customer_count,
        product_count=product_count,
        order_count=order_count,
        seed=seed,
        show_progress=show_progress,
    )
    datasets = generator.generate_all()
    generation_seconds = perf_counter() - generation_started

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        dataset_name: output_dir / f"{dataset_name}.parquet"
        for dataset_name in datasets
    }
    for dataset_name, dataframe in datasets.items():
        dataframe.to_parquet(paths[dataset_name], index=False)
        file_size = paths[dataset_name].stat().st_size
        print(
            f"{paths[dataset_name]}: {file_size:,} bytes "
            f"({file_size / (1024 * 1024):.2f} MiB)"
        )
    print(f"Generation time: {generation_seconds:.2f} seconds")
    LOGGER.info(
        "Generated %d customers, %d products, and %d orders in %.2f seconds",
        customer_count,
        product_count,
        order_count,
        generation_seconds,
    )
    return paths


def main() -> None:
    """Run the data-generation pipeline and report expected failures."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_pipeline()
    except (ImportError, OSError, ValueError):
        LOGGER.exception("Data generation failed")
        raise


if __name__ == "__main__":
    main()
