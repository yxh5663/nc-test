from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmark.parser import parse_benchmark_result, parse_structured, parse_text


TEXT_RESULT = """
Benchmark duration (s): 12.34
Request throughput: 4.5
Output token throughput (tok/s) 100.25
Total token throughput (tok/s): 200.5
Peak concurrent requests: 8
Peak output token throughput: 110
Mean TTFT (ms): 10.1
P95 TTFT: 20.2
P99 TTFT (ms) 30.3
Mean TPOT: 4.1
P95 TPOT (ms): 5.2
P99 TPOT: 6.3
Mean ITL (ms): 3.1
P95 ITL: 4.2
P99 ITL (ms): 5.3
"""


class ParserTests(unittest.TestCase):
    def test_text_parser_uses_labels_and_format_variants(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.log"
            path.write_text(TEXT_RESULT, encoding="utf-8")
            parsed = parse_text(path)
        self.assertTrue(parsed.valid, parsed)
        self.assertEqual(parsed.metrics.duration_s, 12.34)
        self.assertEqual(parsed.metrics.p99_ttft_ms, 30.3)
        self.assertEqual(parsed.metrics.peak_concurrent_requests, 8.0)

    def test_successful_requests_is_not_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.log"
            path.write_text("Successful requests: 99\n" + TEXT_RESULT.replace("Peak concurrent requests: 8\n", ""), encoding="utf-8")
            parsed = parse_text(path)
        self.assertIsNone(parsed.metrics.peak_concurrent_requests)
        self.assertIn("peak_concurrent_requests", parsed.missing_optional)

    def test_structured_result_has_priority(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "bench.log"
            structured = root / "bench.json"
            log.write_text(TEXT_RESULT, encoding="utf-8")
            structured.write_text(
                json.dumps(
                    {
                        "benchmark_duration": 1,
                        "request_throughput": 2,
                        "output_token_throughput": 3,
                        "total_token_throughput": 4,
                        "mean_ttft_ms": 5,
                        "mean_tpot_ms": 6,
                        "mean_itl_ms": 7,
                    }
                ),
                encoding="utf-8",
            )
            parsed = parse_benchmark_result(log, [structured])
        self.assertTrue(parsed.valid)
        self.assertEqual(parsed.metrics.duration_s, 1.0)
        self.assertTrue(parsed.source.startswith("json:"))

    def test_vllm_structured_peak_metric_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vllm.json"
            path.write_text(
                json.dumps(
                    {
                        "duration": 1.5,
                        "request_throughput": 2,
                        "output_throughput": 3,
                        "total_token_throughput": 4,
                        "max_concurrent_requests": 8,
                        "max_output_tokens_per_s": 12,
                        "mean_ttft_ms": 5,
                        "mean_tpot_ms": 6,
                        "mean_itl_ms": 7,
                    }
                ),
                encoding="utf-8",
            )
            parsed = parse_structured(path)
        self.assertTrue(parsed.valid, parsed)
        self.assertEqual(parsed.metrics.peak_concurrent_requests, 8.0)
        self.assertEqual(parsed.metrics.peak_output_token_throughput, 12.0)

    def test_missing_required_metrics_is_invalid_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.log"
            path.write_text("Mean TTFT: 1.0\n", encoding="utf-8")
            parsed = parse_text(path)
        self.assertFalse(parsed.valid)
        self.assertIsNone(parsed.metrics.rps)
        self.assertIn("rps", parsed.missing_required)


if __name__ == "__main__":
    unittest.main()
