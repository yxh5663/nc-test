from __future__ import annotations

import unittest

from benchmark.early_stop import evaluate_latency_early_stop
from benchmark.metrics import BenchmarkMetrics
from utils.config import LatencyEarlyStopConfig


def rule(
    *,
    enabled: bool = True,
    operator: str = "and",
    metrics: tuple[str, ...] = ("ttft", "tpot", "itl"),
    mean_ttft_ms: float | None = 5000,
    mean_tpot_ms: float | None = 50,
    mean_itl_ms: float | None = 20,
) -> LatencyEarlyStopConfig:
    return LatencyEarlyStopConfig(
        enabled=enabled,
        operator=operator,
        metrics=metrics,
        mean_ttft_ms=mean_ttft_ms,
        mean_tpot_ms=mean_tpot_ms,
        mean_itl_ms=mean_itl_ms,
    )


class LatencyEarlyStopTests(unittest.TestCase):
    def test_and_requires_every_selected_metric(self) -> None:
        metrics = BenchmarkMetrics(
            mean_ttft_ms=5001,
            mean_tpot_ms=51,
            mean_itl_ms=20,
        )
        evaluation = evaluate_latency_early_stop(rule(), metrics)

        self.assertFalse(evaluation.triggered)
        self.assertEqual(
            tuple(item.exceeded for item in evaluation.comparisons),
            (True, True, False),
        )

    def test_or_triggers_when_any_selected_metric_exceeds(self) -> None:
        metrics = BenchmarkMetrics(
            mean_ttft_ms=4999,
            mean_tpot_ms=51,
            mean_itl_ms=1,
        )
        evaluation = evaluate_latency_early_stop(
            rule(operator="or", metrics=("ttft", "tpot")),
            metrics,
        )

        self.assertTrue(evaluation.triggered)
        self.assertEqual(
            tuple(item.metric for item in evaluation.comparisons),
            ("ttft", "tpot"),
        )

    def test_single_metric_and_strict_greater_than(self) -> None:
        equal = BenchmarkMetrics(mean_itl_ms=20)
        exceeded = BenchmarkMetrics(mean_itl_ms=20.001)

        self.assertFalse(
            evaluate_latency_early_stop(
                rule(metrics=("itl",)), equal
            ).triggered
        )
        self.assertTrue(
            evaluate_latency_early_stop(
                rule(metrics=("itl",)), exceeded
            ).triggered
        )

    def test_disabled_rule_never_triggers(self) -> None:
        metrics = BenchmarkMetrics(
            mean_ttft_ms=10000,
            mean_tpot_ms=100,
            mean_itl_ms=100,
        )
        evaluation = evaluate_latency_early_stop(
            rule(enabled=False), metrics
        )

        self.assertFalse(evaluation.triggered)
        self.assertEqual(evaluation.comparisons, ())

    def test_programmatic_missing_selected_threshold_fails_closed(self) -> None:
        metrics = BenchmarkMetrics(
            mean_ttft_ms=5001,
            mean_tpot_ms=51,
        )

        for operator in ("and", "or"):
            with self.subTest(operator=operator):
                evaluation = evaluate_latency_early_stop(
                    rule(
                        operator=operator,
                        metrics=("ttft", "tpot"),
                        mean_tpot_ms=None,
                    ),
                    metrics,
                )

                self.assertFalse(evaluation.triggered)


if __name__ == "__main__":
    unittest.main()
