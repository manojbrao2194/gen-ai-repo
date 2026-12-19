"""Benchmark common tabular file formats with synthetic pandas data."""

import argparse
import tracemalloc
from pathlib import Path
from time import perf_counter, process_time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.orc as orc


Writer = Callable[[pd.DataFrame, Path], None]
Reader = Callable[[Path], pd.DataFrame]


def create_data(row_count: int, seed: int = 42) -> pd.DataFrame:
    """Create reproducible synthetic records for the format comparison."""
    if row_count < 1:
        raise ValueError("row_count must be positive")

    rng = np.random.default_rng(seed)
    first_names = np.array(
        ["Avery", "Jordan", "Morgan", "Riley", "Taylor", "Casey", "Jamie"]
    )
    last_names = np.array(
        ["Lee", "Patel", "Garcia", "Kim", "Brown", "Singh", "Chen"]
    )
    names = [
        f"{first} {last}"
        for first, last in zip(
            rng.choice(first_names, row_count),
            rng.choice(last_names, row_count),
        )
    ]
    day_offsets = rng.integers(0, 365 * 5, size=row_count)

    return pd.DataFrame(
        {
            "id": np.arange(1, row_count + 1, dtype=np.int64),
            "name": names,
            "email": [f"user{index}@example.com" for index in range(1, row_count + 1)],
            "amount": np.round(rng.uniform(1, 10_000, size=row_count), 2),
            "date": pd.to_datetime(day_offsets, unit="D", origin="2020-01-01"),
            "category": rng.choice(
                ["Electronics", "Clothing", "Home", "Sports", "Books"],
                row_count,
            ),
        }
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def _write_excel(frame: pd.DataFrame, path: Path) -> None:
    frame.to_excel(path, index=False)


def _read_excel(path: Path) -> pd.DataFrame:
    return pd.read_excel(path)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    frame.to_parquet(path, engine="fastparquet", index=False)


def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="fastparquet")


def _write_orc(frame: pd.DataFrame, path: Path) -> None:
    orc.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)


def _read_orc(path: Path) -> pd.DataFrame:
    return orc.read_table(path).to_pandas()


def _write_feather(frame: pd.DataFrame, path: Path) -> None:
    frame.to_feather(path)


def _read_feather(path: Path) -> pd.DataFrame:
    return pd.read_feather(path)


FORMATS: Dict[str, Tuple[str, Writer, Reader]] = {
    "CSV": (".csv", _write_csv, _read_csv),
    "XLSX": (".xlsx", _write_excel, _read_excel),
    "Parquet": (".parquet", _write_parquet, _read_parquet),
    "ORC": (".orc", _write_orc, _read_orc),
    "Feather": (".feather", _write_feather, _read_feather),
}


def _measure(operation: Callable[[], Any]) -> Tuple[Any, float, float, float]:
    """Return operation result, wall seconds, CPU seconds, and peak MiB."""
    tracing_started_here = not tracemalloc.is_tracing()
    if tracing_started_here:
        tracemalloc.start()
    tracemalloc.reset_peak()
    baseline, _ = tracemalloc.get_traced_memory()
    wall_started = perf_counter()
    cpu_started = process_time()
    try:
        result = operation()
    finally:
        wall_seconds = perf_counter() - wall_started
        cpu_seconds = process_time() - cpu_started
        _, peak = tracemalloc.get_traced_memory()
        peak_mib = max(0, peak - baseline) / (1024 * 1024)
        if tracing_started_here:
            tracemalloc.stop()
    return result, wall_seconds, cpu_seconds, peak_mib


def run_benchmark(
    row_count: int = 500_000,
    output_dir: Path = Path("data/benchmark"),
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Write and read each supported format and return its measured metrics."""
    frame = create_data(row_count, seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    for format_name, (extension, writer, reader) in FORMATS.items():
        path = output_dir / f"benchmark{extension}"
        _, write_seconds, write_cpu, write_peak = _measure(
            lambda: writer(frame, path)
        )
        loaded, read_seconds, read_cpu, read_peak = _measure(lambda: reader(path))

        if loaded.shape != frame.shape or list(loaded.columns) != list(frame.columns):
            raise RuntimeError(f"{format_name} round-trip changed the dataset shape")

        results.append(
            {
                "format": format_name,
                "file_size_mb": path.stat().st_size / (1024 * 1024),
                "write_seconds": write_seconds,
                "read_seconds": read_seconds,
                "peak_memory_mb": max(write_peak, read_peak),
                "cpu_seconds": write_cpu + read_cpu,
            }
        )
        del loaded

    csv_size = next(
        result["file_size_mb"] for result in results if result["format"] == "CSV"
    )
    for result in results:
        result["energy_wh"] = result["cpu_seconds"] * 65 / 3600
        result["space_saved_percent"] = (
            (csv_size - result["file_size_mb"]) / csv_size * 100
        )
    return results


def print_results(results: List[Dict[str, Any]]) -> None:
    """Print measured metrics with CSV-relative file-size savings."""
    headers = (
        "Format",
        "Size (MB)",
        "Write (s)",
        "Read (s)",
        "Peak memory (MB)",
        "CPU (s)",
        "Energy (Wh)",
        "Saved vs CSV",
    )
    rows = [
        (
            result["format"],
            f'{result["file_size_mb"]:.2f}',
            f'{result["write_seconds"]:.2f}',
            f'{result["read_seconds"]:.2f}',
            f'{result["peak_memory_mb"]:.2f}',
            f'{result["cpu_seconds"]:.2f}',
            f'{result["energy_wh"]:.4f}',
            f'{result["space_saved_percent"]:.2f}%',
        )
        for result in results
    ]
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    print(" | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.rjust(widths[index]) for index, value in enumerate(row)))


def main() -> None:
    """Run the benchmark using command-line row and output settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--output-dir", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    try:
        results = run_benchmark(arguments.rows, arguments.output_dir, arguments.seed)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")
    print_results(results)
    print(f"\nBenchmark files written to: {arguments.output_dir.resolve()}")


if __name__ == "__main__":
    main()
