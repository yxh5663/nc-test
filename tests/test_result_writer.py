from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from benchmark.metrics import BenchmarkMetrics
from benchmark.result_writer import CSV_FIELDS, ResultWriter
from utils.config import BenchmarkCase, ModelConfig


MODEL = ModelConfig(
    key="m",
    display_name="Model",
    model_path="/model",
    tokenizer_path="/model",
    served_model_name="model",
    tp=8,
    pp=1,
    dp=1,
    ep=8,
    reasoning_parser="",
    tool_call_parser="",
    extra_args=(),
)
CASE = BenchmarkCase(128, 32, "inf", 1, 2)


class ResultWriterTests(unittest.TestCase):
    def test_exact_header_append_and_resume_skip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "result.csv"
            writer = ResultWriter(csv_path, root / "failures.jsonl")
            writer.append_success(
                MODEL,
                CASE,
                BenchmarkMetrics(
                    duration_s=1,
                    rps=2,
                    generate_throughput_tok_s=3,
                    total_throughput_tok_s=4,
                    mean_ttft_ms=5,
                    mean_tpot_ms=6,
                    mean_itl_ms=7,
                ),
            )
            resumed = ResultWriter(csv_path, root / "failures.jsonl")
            self.assertTrue(resumed.is_completed(CASE))
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(tuple(rows[0]), CSV_FIELDS)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][15], "p99_ttft_ms")

    def test_duplicate_combination_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ResultWriter(root / "result.csv", root / "failures.jsonl")
            metrics = BenchmarkMetrics()
            writer.append_success(MODEL, CASE, metrics)
            with self.assertRaises(ValueError):
                writer.append_success(MODEL, CASE, metrics)


if __name__ == "__main__":
    unittest.main()
