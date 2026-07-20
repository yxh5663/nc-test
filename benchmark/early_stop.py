"""Evaluate configurable mean-latency early-stop rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from benchmark.metrics import BenchmarkMetrics
from utils.config import LatencyEarlyStopConfig


_METRIC_FIELDS = {
    "ttft": "mean_ttft_ms",
    "tpot": "mean_tpot_ms",
    "itl": "mean_itl_ms",
}


@dataclass(frozen=True)
class LatencyComparison:
    metric: str
    field: str
    value_ms: float | None
    threshold_ms: float
    exceeded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "field": self.field,
            "value_ms": self.value_ms,
            "threshold_ms": self.threshold_ms,
            "operator": ">",
            "exceeded": self.exceeded,
        }


@dataclass(frozen=True)
class LatencyEarlyStopEvaluation:
    triggered: bool
    operator: str
    comparisons: tuple[LatencyComparison, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": self.triggered,
            "operator": self.operator,
            "comparisons": [item.to_dict() for item in self.comparisons],
        }


def evaluate_latency_early_stop(
    rule: LatencyEarlyStopConfig,
    metrics: BenchmarkMetrics,
) -> LatencyEarlyStopEvaluation:
    """Return whether a successful benchmark result crosses the rule."""

    if not rule.enabled:
        return LatencyEarlyStopEvaluation(False, rule.operator, ())

    comparisons: list[LatencyComparison] = []
    for metric in rule.metrics:
        field = _METRIC_FIELDS[metric]
        threshold = rule.threshold_for(metric)
        if threshold is None:
            # load_config rejects this for an enabled rule. Keep this defensive
            # path so programmatic AppConfig construction fails closed instead
            # of silently weakening an AND rule by dropping one condition.
            return LatencyEarlyStopEvaluation(
                False,
                rule.operator,
                tuple(comparisons),
            )
        value = getattr(metrics, field)
        comparisons.append(
            LatencyComparison(
                metric=metric,
                field=field,
                value_ms=value,
                threshold_ms=threshold,
                exceeded=value is not None and value > threshold,
            )
        )

    decisions = tuple(item.exceeded for item in comparisons)
    triggered = bool(decisions) and (
        all(decisions) if rule.operator == "and" else any(decisions)
    )
    return LatencyEarlyStopEvaluation(
        triggered,
        rule.operator,
        tuple(comparisons),
    )


__all__ = (
    "LatencyComparison",
    "LatencyEarlyStopEvaluation",
    "evaluate_latency_early_stop",
)
