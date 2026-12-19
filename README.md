# E-commerce Data Pipeline

A small Python project that generates synthetic customers, products, and orders as pandas DataFrames or CSV files, then uses PySpark to produce sales insights. All generated records are fictional and are intended for development and testing.

## Project structure

```text
.
├── data/
│   ├── processed/          # Spark analytics output (generated)
│   └── raw/                # Synthetic Parquet/CSV input (generated)
├── main.py                 # Generate and save the default Parquet datasets
├── notebooks/              # Jupyter notebooks
├── run_analytics.py        # Display sales summaries and operation timings
├── src/
│   ├── __init__.py
│   ├── config.py            # Paths and data-generation settings
│   ├── data_generator.py    # Fake data generation
│   └── spark_analytics.py   # PySpark analysis and output
├── tests/
│   └── test_data_generator.py
├── .gitignore
└── requirements.txt
```

## Setup

Use Python 3.9 or newer. PySpark also requires a compatible Java runtime (Java 17 is recommended for Spark 4) and `JAVA_HOME` configured.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the pipeline

Generate the default 100,000 customers, 10,000 products, and 1,000,000 orders as Parquet:

```bash
python main.py
```

This writes `customers.parquet`, `products.parquet`, and `orders.parquet` under `data/raw/` and reports the generation time and file sizes. Pareto-weighted sampling distributes 80% of orders among 20% of customers. To generate a smaller dataset, set `CUSTOMER_COUNT`, `PRODUCT_COUNT`, and `ORDER_COUNT`. Then run the Spark analyses:

```bash
python -m src.spark_analytics
```

The analytics loader reads Parquet files when available, or CSV files generated with `python -m src.data_generator`. Analytics output is written under `data/processed/` as Spark CSV output directories: `sales_by_category/`, `monthly_sales/`, `top_products/`, and `top_customers/`. Override the input/output locations and generated row counts with the `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `CUSTOMER_COUNT`, `PRODUCT_COUNT`, and `ORDER_COUNT` environment variables.

To display the top customers, category sales, and monthly trends with per-operation timings, run:

```bash
python run_analytics.py
```

## Benchmark file formats

Compare CSV, XLSX, Parquet (fastparquet), ORC, and Feather using a synthetic
500,000-row DataFrame:

```bash
python -m src.file_format_benchmark
```

The script reports file size, write/read wall time, peak traced Python memory,
CPU time, estimated energy (CPU seconds × 65 W / 3600), and space savings
relative to CSV. Benchmark files are written to `data/benchmark/` by default.
Use `--rows` and `--output-dir` to change the row count or destination.

## Tests

```bash
python -m unittest discover -s tests -v
```
