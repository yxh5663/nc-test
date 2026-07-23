from __future__ import annotations

import csv
import shlex
import tempfile
import unittest
from dataclasses import replace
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
MTP_ARGS = (
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
)


class ResultWriterTests(unittest.TestCase):
    def test_exact_header_append_and_resume_skip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "result.csv"
            writer = ResultWriter(csv_path, root / "failures.jsonl")
            model = replace(MODEL, extra_args=MTP_ARGS)
            writer.append_success(
                model,
                CASE,
                BenchmarkMetrics(
                    duration_s=1,
                    rps=2,
                    total_input_tokens=10,
                    total_output_tokens=3,
                    input_throughput_tok_s=1,
                    generate_throughput_tok_s=3,
                    total_throughput_tok_s=4,
                    mean_ttft_ms=5,
                    mean_tpot_ms=6,
                    mean_itl_ms=7,
                ),
            )
            resumed = ResultWriter(csv_path, root / "failures.jsonl")
            self.assertTrue(resumed.is_completed(CASE))
            resumed_metrics = resumed.completed_metrics(CASE)
            self.assertIsNotNone(resumed_metrics)
            assert resumed_metrics is not None
            self.assertEqual(resumed_metrics.mean_ttft_ms, 5)
            self.assertEqual(resumed_metrics.mean_tpot_ms, 6)
            self.assertEqual(resumed_metrics.mean_itl_ms, 7)
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            with csv_path.open(encoding="utf-8", newline="") as handle:
                result = list(csv.DictReader(handle))[0]
        self.assertEqual(tuple(rows[0]), CSV_FIELDS)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][15], "p99_ttft_ms")
        self.assertEqual(rows[0][-1], "server_extra_args")
        self.assertEqual(result["total_input_tokens"], "10")
        self.assertEqual(result["total_output_tokens"], "3")
        self.assertEqual(result["input_throughput_tok_s"], "1")
        self.assertEqual(result["gpu_count"], "8")
        self.assertEqual(float(result["per_gpu_total_throughput_tok_s"]), 0.5)
        self.assertEqual(float(result["per_gpu_output_throughput_tok_s"]), 0.375)
        self.assertEqual(float(result["per_gpu_input_throughput_tok_s"]), 0.125)
        self.assertEqual(float(result["per_gpu_qps"]), 0.25)
        self.assertEqual(
            result["server_extra_args"],
            "--speculative-algorithm NEXTN --speculative-num-steps 3 "
            "--speculative-eagle-topk 1 --speculative-num-draft-tokens 4",
        )

    def test_gpu_count_uses_physical_parallel_ranks(self) -> None:
        tp2_pp2 = replace(MODEL, tp=2, pp=2, dp=1, ep=8)
        regular_dp = replace(tp2_pp2, dp=2)
        dp_attention = replace(
            regular_dp,
            extra_args=("--enable-dp-attention",),
        )

        self.assertEqual(tp2_pp2.gpu_count, 4)
        self.assertEqual(regular_dp.gpu_count, 8)
        self.assertEqual(dp_attention.gpu_count, 4)

    def test_extra_args_preserve_json_and_spaces_through_csv(self) -> None:
        extra_args = (
            "--speculative-config",
            '{"method":"ngram","label":"two words"}',
        )
        model = replace(MODEL, extra_args=extra_args)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "result.csv"
            writer = ResultWriter(csv_path, root / "failures.jsonl")
            writer.append_success(model, CASE, BenchmarkMetrics())
            with csv_path.open(encoding="utf-8", newline="") as handle:
                row = list(csv.DictReader(handle))[0]

        self.assertEqual(shlex.split(row["server_extra_args"]), list(extra_args))

    def test_duplicate_combination_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ResultWriter(root / "result.csv", root / "failures.jsonl")
            metrics = BenchmarkMetrics()
            writer.append_success(MODEL, CASE, metrics)
            with self.assertRaises(ValueError):
                writer.append_success(MODEL, CASE, metrics)

    def test_blank_mean_metrics_are_restored_as_none(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "result.csv"
            writer = ResultWriter(csv_path, root / "failures.jsonl")
            writer.append_success(MODEL, CASE, BenchmarkMetrics())

            resumed = ResultWriter(csv_path, root / "failures.jsonl")
            restored = resumed.completed_metrics(CASE)

        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertIsNone(restored.mean_ttft_ms)
        self.assertIsNone(restored.mean_tpot_ms)
        self.assertIsNone(restored.mean_itl_ms)

    def test_invalid_persisted_mean_metric_is_rejected(self) -> None:
        invalid_values = ("invalid", "-1", "nan", "inf")
        for value in invalid_values:
            with self.subTest(value=value):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    csv_path = root / "result.csv"
                    writer = ResultWriter(csv_path, root / "failures.jsonl")
                    writer.append_success(
                        MODEL,
                        CASE,
                        BenchmarkMetrics(
                            mean_ttft_ms=1,
                            mean_tpot_ms=2,
                            mean_itl_ms=3,
                        ),
                    )
                    with csv_path.open(
                        "r", encoding="utf-8", newline=""
                    ) as handle:
                        rows = list(csv.reader(handle))
                    rows[1][CSV_FIELDS.index("mean_ttft_ms")] = value
                    with csv_path.open(
                        "w", encoding="utf-8", newline=""
                    ) as handle:
                        csv.writer(handle).writerows(rows)

                    with self.assertRaisesRegex(ValueError, "2"):
                        ResultWriter(csv_path, root / "failures.jsonl")

    def test_short_persisted_row_reports_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "result.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(CSV_FIELDS)
                writer.writerow(
                    (
                        MODEL.display_name,
                        MODEL.parallel_mode,
                        CASE.input_len,
                        CASE.output_len,
                        CASE.request_rate,
                        CASE.max_concurrency,
                        CASE.num_prompts,
                    )
                )

            with self.assertRaisesRegex(ValueError, "2"):
                ResultWriter(csv_path, root / "failures.jsonl")


if __name__ == "__main__":
    unittest.main()
