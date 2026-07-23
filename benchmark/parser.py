"""Parse framework benchmark JSON first, then stable label-based text output."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from benchmark.metrics import BenchmarkMetrics, OPTIONAL_METRICS, REQUIRED_METRICS


@dataclass(frozen=True)
class ParseResult:
    metrics: BenchmarkMetrics
    source: str
    missing_required: tuple[str, ...]
    missing_optional: tuple[str, ...]
    error: str = ""

    @property
    def valid(self) -> bool:
        return not self.error and not self.missing_required


_ALIASES: dict[str, tuple[str, ...]] = {
    "peak_concurrent_requests": (
        "peak_concurrent_requests",
        "peak_concurrency",
        "max_concurrent_requests",
        "max_concurrent_requests_observed",
    ),
    "duration_s": (
        "benchmark_duration",
        "benchmark_duration_s",
        "duration",
        "duration_s",
    ),
    "rps": ("request_throughput", "request_throughput_req_s", "rps"),
    "total_input_tokens": (
        "total_input_tokens",
        "total_prompt_tokens",
        "total_input",
    ),
    "total_output_tokens": (
        "total_output_tokens",
        "total_generated_tokens",
        "total_output",
    ),
    "input_throughput_tok_s": (
        "input_token_throughput",
        "input_throughput",
        "input_throughput_tok_s",
    ),
    "generate_throughput_tok_s": (
        "output_token_throughput",
        "output_throughput",
        "generate_throughput_tok_s",
    ),
    "total_throughput_tok_s": (
        "total_token_throughput",
        "total_throughput",
        "total_throughput_tok_s",
    ),
    "peak_output_token_throughput": (
        "peak_output_token_throughput",
        "peak_output_throughput",
        "max_output_tokens_per_s",
    ),
    "mean_ttft_ms": ("mean_ttft", "mean_ttft_ms"),
    "p95_ttft_ms": ("p95_ttft", "p95_ttft_ms"),
    "p99_ttft_ms": ("p99_ttft", "p99_ttft_ms"),
    "mean_tpot_ms": ("mean_tpot", "mean_tpot_ms"),
    "p95_tpot_ms": ("p95_tpot", "p95_tpot_ms"),
    "p99_tpot_ms": ("p99_tpot", "p99_tpot_ms"),
    "mean_itl_ms": ("mean_itl", "mean_itl_ms"),
    "p95_itl_ms": ("p95_itl", "p95_itl_ms"),
    "p99_itl_ms": ("p99_itl", "p99_itl_ms"),
}

_TEXT_LABELS: dict[str, tuple[str, ...]] = {
    "peak_concurrent_requests": ("Peak concurrent requests",),
    "duration_s": ("Benchmark duration",),
    "rps": ("Request throughput",),
    "total_input_tokens": ("Total input tokens",),
    "total_output_tokens": ("Total output tokens", "Total generated tokens"),
    "input_throughput_tok_s": ("Input token throughput",),
    "generate_throughput_tok_s": ("Output token throughput",),
    "total_throughput_tok_s": ("Total token throughput",),
    "peak_output_token_throughput": ("Peak output token throughput",),
    "mean_ttft_ms": ("Mean TTFT",),
    "p95_ttft_ms": ("P95 TTFT",),
    "p99_ttft_ms": ("P99 TTFT",),
    "mean_tpot_ms": ("Mean TPOT",),
    "p95_tpot_ms": ("P95 TPOT",),
    "p99_tpot_ms": ("P99 TPOT",),
    "mean_itl_ms": ("Mean ITL",),
    "p95_itl_ms": ("P95 ITL",),
    "p99_itl_ms": ("P99 ITL",),
}

_NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


def _normalize_key(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"\([^)]*\)", "", value)
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        match = re.search(_NUMBER, value.strip())
        if not match:
            return None
        result = float(match.group(1))
    else:
        return None
    if not math.isfinite(result) or result < 0:
        return None
    return result


def _flatten_json(value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = _normalize_key(str(key))
            if not isinstance(child, (Mapping, list)):
                output.setdefault(normalized, child)
            _flatten_json(child, output)
    elif isinstance(value, list):
        for child in value:
            _flatten_json(child, output)


def _metrics_from_values(values: Mapping[str, Any]) -> BenchmarkMetrics:
    normalized = {_normalize_key(key): value for key, value in values.items()}
    parsed: dict[str, float | int | None] = {}
    for field_name, aliases in _ALIASES.items():
        number = next(
            (
                number
                for alias in aliases
                if (number := _numeric(normalized.get(alias))) is not None
            ),
            None,
        )
        if field_name in {"total_input_tokens", "total_output_tokens"}:
            number = (
                int(number)
                if number is not None and number.is_integer()
                else None
            )
        parsed[field_name] = number
    if parsed["input_throughput_tok_s"] is None:
        total_input_tokens = parsed["total_input_tokens"]
        duration_s = parsed["duration_s"]
        if (
            total_input_tokens is not None
            and duration_s is not None
            and duration_s > 0
        ):
            # Current vLLM structured output records the input-token total but
            # not a separate input-throughput field.  Deriving it from the same
            # benchmark duration preserves the framework's aggregate semantics.
            parsed["input_throughput_tok_s"] = total_input_tokens / duration_s
    return BenchmarkMetrics(**parsed)


def _result(metrics: BenchmarkMetrics, source: str, error: str = "") -> ParseResult:
    values = metrics.as_dict()
    missing_required = tuple(sorted(name for name in REQUIRED_METRICS if values[name] is None))
    missing_optional = tuple(sorted(name for name in OPTIONAL_METRICS if values[name] is None))
    return ParseResult(metrics, source, missing_required, missing_optional, error)


def parse_structured(path: Path) -> ParseResult:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return _result(BenchmarkMetrics(), f"json:{path}", str(exc))
    try:
        if path.suffix.lower() == ".jsonl":
            documents = [
                json.loads(line) for line in text.splitlines() if line.strip()
            ]
            document: Any = documents[-1] if documents else {}
        else:
            document = json.loads(text)
    except json.JSONDecodeError as exc:
        return _result(BenchmarkMetrics(), f"json:{path}", f"JSON 解析失败: {exc}")
    flattened: dict[str, Any] = {}
    _flatten_json(document, flattened)
    return _result(_metrics_from_values(flattened), f"json:{path}")


def parse_text(path: Path) -> ParseResult:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return _result(BenchmarkMetrics(), f"text:{path}", str(exc))
    values: dict[str, float] = {}
    for field_name, labels in _TEXT_LABELS.items():
        for label in labels:
            pattern = re.compile(
                rf"(?im)^\s*{re.escape(label)}(?:\s*\([^\r\n)]*\))?\s*(?::|=)?\s*{_NUMBER}"
            )
            match = pattern.search(text)
            if match:
                number = _numeric(match.group(1))
                if number is not None:
                    values[field_name] = number
                    break
    return _result(_metrics_from_values(values), f"text:{path}")


def parse_benchmark_result(
    log_path: Path, structured_paths: Iterable[Path] = ()
) -> ParseResult:
    existing = [path for path in structured_paths if path.is_file()]
    if existing:
        # Structured output is authoritative. Do not silently merge text fields from a
        # different schema or run.
        return parse_structured(existing[0])
    return parse_text(log_path)
