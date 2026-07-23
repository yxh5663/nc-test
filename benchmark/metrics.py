"""Normalized benchmark metrics."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class BenchmarkMetrics:
    peak_concurrent_requests: float | None = None
    duration_s: float | None = None
    rps: float | None = None
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    input_throughput_tok_s: float | None = None
    generate_throughput_tok_s: float | None = None
    total_throughput_tok_s: float | None = None
    peak_output_token_throughput: float | None = None
    mean_ttft_ms: float | None = None
    p95_ttft_ms: float | None = None
    p99_ttft_ms: float | None = None
    mean_tpot_ms: float | None = None
    p95_tpot_ms: float | None = None
    p99_tpot_ms: float | None = None
    mean_itl_ms: float | None = None
    p95_itl_ms: float | None = None
    p99_itl_ms: float | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


REQUIRED_METRICS = frozenset(
    {
        "duration_s",
        "rps",
        "total_input_tokens",
        "total_output_tokens",
        "input_throughput_tok_s",
        "generate_throughput_tok_s",
        "total_throughput_tok_s",
        "mean_ttft_ms",
        "mean_tpot_ms",
        "mean_itl_ms",
    }
)

OPTIONAL_METRICS = frozenset(
    field.name for field in fields(BenchmarkMetrics)
) - REQUIRED_METRICS
