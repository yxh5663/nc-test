"""Strict, dependency-free metrics for WAN image-to-video serving runs."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class WanMetrics:
    """Aggregate metrics for one deployment/workload/traffic combination."""

    duration_s: float
    total_requests: int
    completed_requests: int
    failed_requests: int
    completed_outputs: int
    request_throughput_req_s: float
    output_throughput_outputs_s: float
    mean_latency_s: float
    median_latency_s: float
    p50_latency_s: float
    p90_latency_s: float
    p95_latency_s: float
    p99_latency_s: float

    @property
    def strict_success(self) -> bool:
        """Whether every non-empty requested job completed with an output reference."""

        return (
            self.total_requests > 0
            and self.completed_requests == self.total_requests
            and self.failed_requests == 0
            and self.completed_outputs >= self.completed_requests
        )

    # Names used by SGLang's diffusion benchmark are exposed as read-only aliases.
    @property
    def throughput_qps(self) -> float:
        return self.request_throughput_req_s

    @property
    def output_throughput_ops(self) -> float:
        return self.output_throughput_outputs_s

    def as_dict(self) -> dict[str, float | int | bool]:
        payload: dict[str, float | int | bool] = asdict(self)
        payload["strict_success"] = self.strict_success
        return payload


def _percentile(values: list[float], percentile: float) -> float:
    """Return the linearly interpolated percentile used by NumPy's default."""

    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _strictly_completed(result: Any) -> bool:
    """Defensively re-check the strict client success contract."""

    status = str(getattr(result, "status", "")).strip().lower()
    output_references = getattr(result, "output_references", ())
    try:
        has_output = any(
            isinstance(reference, str) and bool(reference.strip())
            for reference in output_references
        )
    except TypeError:
        has_output = False
    return bool(getattr(result, "success", False)) and status == "completed" and has_output


def calculate_metrics(results: Iterable[Any], duration_s: float) -> WanMetrics:
    """Calculate WAN metrics from request-result-like objects.

    A request contributes to completed metrics only when it is explicitly marked
    successful, has terminal status ``completed``, and contains at least one
    non-empty output reference.  This keeps metrics strict even when tests or
    callers construct result objects themselves.
    """

    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError(f"duration_s must be finite and non-negative: {duration_s!r}")

    records = tuple(results)
    completed = tuple(record for record in records if _strictly_completed(record))
    latencies: list[float] = []
    completed_outputs = 0
    for record in completed:
        latency = float(getattr(record, "latency_s", 0.0))
        if math.isfinite(latency) and latency >= 0:
            latencies.append(latency)
        references = getattr(record, "output_references", ())
        completed_outputs += sum(
            1
            for reference in references
            if isinstance(reference, str) and bool(reference.strip())
        )

    total = len(records)
    completed_count = len(completed)
    failed_count = total - completed_count
    divisor = duration_s if duration_s > 0 else None

    return WanMetrics(
        duration_s=duration_s,
        total_requests=total,
        completed_requests=completed_count,
        failed_requests=failed_count,
        completed_outputs=completed_outputs,
        request_throughput_req_s=completed_count / divisor if divisor else 0.0,
        output_throughput_outputs_s=completed_outputs / divisor if divisor else 0.0,
        mean_latency_s=statistics.fmean(latencies) if latencies else 0.0,
        median_latency_s=statistics.median(latencies) if latencies else 0.0,
        p50_latency_s=_percentile(latencies, 50),
        p90_latency_s=_percentile(latencies, 90),
        p95_latency_s=_percentile(latencies, 95),
        p99_latency_s=_percentile(latencies, 99),
    )


__all__ = ["WanMetrics", "calculate_metrics"]
