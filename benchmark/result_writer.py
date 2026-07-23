"""Crash-resistant UTF-8 CSV and JSONL result persistence."""

from __future__ import annotations

import csv
import json
import math
import os
import shlex
import threading
from pathlib import Path
from typing import Any, Mapping

from benchmark.metrics import BenchmarkMetrics
from utils.config import BenchmarkCase, ModelConfig, normalize_request_rate
from utils.naming import iso_now


CSV_FIELDS = (
    "model",
    "并行模式(dp/pp/tp/ep)",
    "input",
    "output",
    "request_rate",
    "max_concurrency",
    "num_prompts",
    "Peak_concurrent_requests",
    "duration_s",
    "rps",
    "generate_throughput_tok_s",
    "total_throughput_tok_s",
    "Peak_output_token_throughput",
    "mean_ttft_ms",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "p95_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "p95_itl_ms",
    "p99_itl_ms",
    "total_input_tokens",
    "total_output_tokens",
    "input_throughput_tok_s",
    "gpu_count",
    "per_gpu_total_throughput_tok_s",
    "per_gpu_output_throughput_tok_s",
    "per_gpu_input_throughput_tok_s",
    "per_gpu_qps",
    "server_extra_args",
)


def _display_number(value: float | None) -> str | float:
    if value is None:
        return ""
    return value


def _display_token_count(value: int | float | None) -> str | float | int:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _per_gpu(value: float | None, gpu_count: int) -> str | float:
    if value is None:
        return ""
    if gpu_count < 1:
        raise ValueError(f"GPU/DCU 数必须为正整数，当前为 {gpu_count}")
    return value / gpu_count


def _optional_float(value: str | None) -> float | None:
    if value is None:
        raise ValueError("missing metric value")
    stripped = value.strip()
    if not stripped:
        return None
    parsed = float(stripped)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"invalid metric value: {value!r}")
    return parsed


class ResultWriter:
    def __init__(self, csv_path: Path, failures_path: Path) -> None:
        self.csv_path = csv_path
        self.failures_path = failures_path
        self._lock = threading.Lock()
        self._completed: set[tuple[int, int, str, int, int]] = set()
        self._completed_metrics: dict[
            tuple[int, int, str, int, int], BenchmarkMetrics
        ] = {}
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.failures_path.parent.mkdir(parents=True, exist_ok=True)
        if self.csv_path.exists() and self.csv_path.stat().st_size:
            self._completed = self._read_completed()
        else:
            with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(CSV_FIELDS)
                handle.flush()
                os.fsync(handle.fileno())

    def _read_completed(self) -> set[tuple[int, int, str, int, int]]:
        completed: set[tuple[int, int, str, int, int]] = set()
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                raise ValueError(f"CSV 表头与当前版本不兼容: {self.csv_path}")
            for line_number, row in enumerate(reader, start=2):
                try:
                    key = (
                        int(row["input"]),
                        int(row["output"]),
                        normalize_request_rate(row["request_rate"]),
                        int(row["max_concurrency"]),
                        int(row["num_prompts"]),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"CSV 第 {line_number} 行组合字段无效: {self.csv_path}"
                    ) from exc
                if key in completed:
                    raise ValueError(f"CSV 存在重复测试组合: {key}")
                completed.add(key)
                try:
                    self._completed_metrics[key] = BenchmarkMetrics(
                        mean_ttft_ms=_optional_float(row["mean_ttft_ms"]),
                        mean_tpot_ms=_optional_float(row["mean_tpot_ms"]),
                        mean_itl_ms=_optional_float(row["mean_itl_ms"]),
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(
                        f"CSV 第 {line_number} 行延迟指标无效: {self.csv_path}"
                    ) from exc
        return completed

    @property
    def completed_keys(self) -> frozenset[tuple[int, int, str, int, int]]:
        return frozenset(self._completed)

    def is_completed(self, case: BenchmarkCase) -> bool:
        return case.key in self._completed

    def completed_metrics(self, case: BenchmarkCase) -> BenchmarkMetrics | None:
        return self._completed_metrics.get(case.key)

    def append_success(
        self,
        model: ModelConfig,
        case: BenchmarkCase,
        metrics: BenchmarkMetrics,
    ) -> None:
        with self._lock:
            if case.key in self._completed:
                raise ValueError(f"拒绝重复写入测试组合: {case.key}")
            row = (
                model.display_name,
                model.parallel_mode,
                case.input_len,
                case.output_len,
                case.request_rate,
                case.max_concurrency,
                case.num_prompts,
                _display_number(metrics.peak_concurrent_requests),
                _display_number(metrics.duration_s),
                _display_number(metrics.rps),
                _display_number(metrics.generate_throughput_tok_s),
                _display_number(metrics.total_throughput_tok_s),
                _display_number(metrics.peak_output_token_throughput),
                _display_number(metrics.mean_ttft_ms),
                _display_number(metrics.p95_ttft_ms),
                _display_number(metrics.p99_ttft_ms),
                _display_number(metrics.mean_tpot_ms),
                _display_number(metrics.p95_tpot_ms),
                _display_number(metrics.p99_tpot_ms),
                _display_number(metrics.mean_itl_ms),
                _display_number(metrics.p95_itl_ms),
                _display_number(metrics.p99_itl_ms),
                _display_token_count(metrics.total_input_tokens),
                _display_token_count(metrics.total_output_tokens),
                _display_number(metrics.input_throughput_tok_s),
                model.gpu_count,
                _per_gpu(metrics.total_throughput_tok_s, model.gpu_count),
                _per_gpu(metrics.generate_throughput_tok_s, model.gpu_count),
                _per_gpu(metrics.input_throughput_tok_s, model.gpu_count),
                _per_gpu(metrics.rps, model.gpu_count),
                shlex.join(model.extra_args),
            )
            with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
            self._completed.add(case.key)
            self._completed_metrics[case.key] = metrics

    def append_failure(self, payload: Mapping[str, Any]) -> None:
        record = dict(payload)
        record.setdefault("timestamp", iso_now())
        with self._lock:
            with self.failures_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
