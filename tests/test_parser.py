from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmark.parser import parse_benchmark_result, parse_structured, parse_text


TEXT_RESULT = """
Benchmark duration (s): 12.34
Total input tokens: 1234
Total generated tokens: 567
Request throughput: 4.5
Input token throughput (tok/s): 99.99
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
        self.assertEqual(parsed.metrics.total_input_tokens, 1234)
        self.assertEqual(parsed.metrics.total_output_tokens, 567)
        self.assertEqual(parsed.metrics.input_throughput_tok_s, 99.99)
        self.assertEqual(parsed.metrics.p99_ttft_ms, 30.3)
        self.assertEqual(parsed.metrics.peak_concurrent_requests, 8.0)

    def test_successful_requests_is_not_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.log"
            path.write_text("Successful requests: 99\n" + TEXT_RESULT.replace("Peak concurrent requests: 8\n", ""), encoding="utf-8")
            parsed = parse_text(path)
        self.assertIsNone(parsed.metrics.peak_concurrent_requests)
        self.assertIn("peak_concurrent_requests", parsed.missing_optional)

    def test_sglang_total_output_tokens_text_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.log"
            path.write_text(
                TEXT_RESULT.replace("Total generated tokens", "Total output tokens"),
                encoding="utf-8",
            )
            parsed = parse_text(path)
        self.assertTrue(parsed.valid, parsed)
        self.assertEqual(parsed.metrics.total_output_tokens, 567)

    def test_vllm_text_derives_input_throughput(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.log"
            path.write_text(
                TEXT_RESULT.replace(
                    "Input token throughput (tok/s): 99.99\n", ""
                ),
                encoding="utf-8",
            )
            parsed = parse_text(path)
        self.assertTrue(parsed.valid, parsed)
        self.assertEqual(parsed.metrics.input_throughput_tok_s, 100.0)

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
                        "total_input_tokens": 8,
                        "total_output_tokens": 3,
                        "input_throughput": 8,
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
        self.assertEqual(parsed.metrics.total_input_tokens, 8)
        self.assertEqual(parsed.metrics.total_output_tokens, 3)
        self.assertEqual(parsed.metrics.input_throughput_tok_s, 8.0)
        self.assertTrue(parsed.source.startswith("json:"))

    def test_vllm_structured_peak_metric_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vllm.json"
            path.write_text(
                json.dumps(
                    {
                        "duration": 1.5,
                        "request_throughput": 2,
                        "total_input_tokens": 12,
                        "total_output_tokens": 6,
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
        self.assertEqual(parsed.metrics.total_input_tokens, 12)
        self.assertEqual(parsed.metrics.total_output_tokens, 6)
        self.assertEqual(parsed.metrics.input_throughput_tok_s, 8.0)
        self.assertEqual(parsed.metrics.peak_concurrent_requests, 8.0)
        self.assertEqual(parsed.metrics.peak_output_token_throughput, 12.0)

    def test_token_totals_must_be_non_negative_integers(self) -> None:
        base = {
            "duration": 1,
            "request_throughput": 2,
            "total_input_tokens": 8,
            "total_output_tokens": 6,
            "input_throughput": 8,
            "output_throughput": 6,
            "total_token_throughput": 14,
            "mean_ttft_ms": 5,
            "mean_tpot_ms": 6,
            "mean_itl_ms": 7,
        }
        for field_name, invalid_value in (
            ("total_input_tokens", -1),
            ("total_input_tokens", 1.5),
            ("total_output_tokens", -1),
            ("total_output_tokens", 1.5),
        ):
            with self.subTest(field_name=field_name, value=invalid_value):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "invalid.json"
                    path.write_text(
                        json.dumps({**base, field_name: invalid_value}),
                        encoding="utf-8",
                    )
                    parsed = parse_structured(path)
                self.assertFalse(parsed.valid)
                self.assertIsNone(getattr(parsed.metrics, field_name))
                self.assertIn(field_name, parsed.missing_required)

    def test_integral_float_token_totals_are_accepted_as_integers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(
                json.dumps(
                    {
                        "duration": 1,
                        "request_throughput": 2,
                        "total_input_tokens": 160.0,
                        "total_output_tokens": "50.0",
                        "input_throughput": 160,
                        "output_throughput": 50,
                        "total_token_throughput": 210,
                        "mean_ttft_ms": 5,
                        "mean_tpot_ms": 6,
                        "mean_itl_ms": 7,
                    }
                ),
                encoding="utf-8",
            )
            parsed = parse_structured(path)
        self.assertTrue(parsed.valid, parsed)
        self.assertEqual(parsed.metrics.total_input_tokens, 160)
        self.assertEqual(parsed.metrics.total_output_tokens, 50)
        self.assertIsInstance(parsed.metrics.total_input_tokens, int)
        self.assertIsInstance(parsed.metrics.total_output_tokens, int)

    def test_missing_required_metrics_is_invalid_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.log"
            path.write_text("Mean TTFT: 1.0\n", encoding="utf-8")
            parsed = parse_text(path)
        self.assertFalse(parsed.valid)
        self.assertIsNone(parsed.metrics.rps)
        self.assertIn("rps", parsed.missing_required)
        self.assertIn("total_input_tokens", parsed.missing_required)
        self.assertIn("total_output_tokens", parsed.missing_required)
        self.assertIn("input_throughput_tok_s", parsed.missing_required)


if __name__ == "__main__":
    unittest.main()
