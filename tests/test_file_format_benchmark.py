"""Tests for tabular file-format benchmarking."""

import tempfile
import unittest
from pathlib import Path

from src.file_format_benchmark import create_data, run_benchmark


class FileFormatBenchmarkTests(unittest.TestCase):
    def test_create_data_has_requested_schema_and_unique_ids(self) -> None:
        frame = create_data(12, seed=3)

        self.assertEqual(len(frame), 12)
        self.assertEqual(
            list(frame.columns),
            ["id", "name", "email", "amount", "date", "category"],
        )
        self.assertEqual(frame["id"].nunique(), 12)

    def test_benchmarks_round_trip_all_formats_and_uses_csv_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results = run_benchmark(12, Path(temporary_directory), seed=3)

            self.assertEqual(
                [result["format"] for result in results],
                ["CSV", "XLSX", "Parquet", "ORC", "Feather"],
            )
            self.assertTrue(
                all(result["file_size_mb"] > 0 for result in results)
            )
            self.assertEqual(results[0]["space_saved_percent"], 0)
            self.assertTrue(
                all(result["energy_wh"] >= 0 for result in results)
            )

    def test_rejects_non_positive_row_count(self) -> None:
        with self.assertRaises(ValueError):
            create_data(0)


if __name__ == "__main__":
    unittest.main()
