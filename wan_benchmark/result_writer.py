"""Crash-resistant WAN CSV, JSON, and JSONL persistence."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

from utils.naming import iso_now
from utils.status import atomic_write_json
from wan_benchmark.metrics import WanMetrics


CSV_FIELDS = (
    "case_key",
    "case_name",
    "model_path",
    "workload_key",
    "width",
    "height",
    "num_frames",
    "num_inference_steps",
    "fps",
    "seed",
    "num_prompts",
    "request_rate",
    "max_concurrency",
    "num_outputs_per_prompt",
    "duration_s",
    "total_requests",
    "completed_requests",
    "failed_requests",
    "completed_outputs",
    "request_throughput_req_s",
    "output_throughput_outputs_s",
    "mean_latency_s",
    "median_latency_s",
    "p50_latency_s",
    "p90_latency_s",
    "p95_latency_s",
    "p99_latency_s",
    "metadata_json",
)


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _metadata_value(metadata: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in metadata:
            value = metadata[name]
            return "" if value is None else value
    return ""


def _normalize_case_key(case_key: str) -> str:
    normalized = str(case_key).strip()
    if not normalized:
        raise ValueError("case_key must not be empty")
    return normalized


def _as_serializable_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        payload = as_dict()
        if isinstance(payload, Mapping):
            return dict(payload)
    raise TypeError("payload must be a mapping or expose as_dict() returning a mapping")


def _atomic_write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(
                    json.dumps(
                        dict(record),
                        ensure_ascii=False,
                        sort_keys=True,
                        default=_json_default,
                    )
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_request_records(path: Path, results: Iterable[Any]) -> None:
    """Atomically write one JSON object per request in deterministic order."""

    _atomic_write_jsonl(path, (_as_serializable_payload(result) for result in results))


def write_summary(path: Path, benchmark_result: Any) -> None:
    """Atomically write a benchmark result or already-built summary mapping."""

    payload = _as_serializable_payload(benchmark_result)
    payload.setdefault("written_at", iso_now())
    json_safe_payload = json.loads(
        json.dumps(payload, ensure_ascii=False, default=_json_default)
    )
    atomic_write_json(path, json_safe_payload)


class WanResultWriter:
    """Write formal CSV rows only for strictly successful combinations."""

    def __init__(self, csv_path: Path, failures_path: Path) -> None:
        self.csv_path = Path(csv_path)
        self.failures_path = Path(failures_path)
        self._lock = threading.Lock()
        self._completed: set[str] = set()
        if self.csv_path.exists() and self.csv_path.stat().st_size:
            self._completed = self._read_completed()

    def _read_completed(self) -> set[str]:
        completed: set[str] = set()
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                raise ValueError(f"WAN CSV header is incompatible: {self.csv_path}")
            for line_number, row in enumerate(reader, start=2):
                try:
                    key = _normalize_case_key(row["case_key"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"WAN CSV line {line_number} has an invalid case_key: {self.csv_path}"
                    ) from exc
                if key in completed:
                    raise ValueError(f"WAN CSV contains duplicate case_key {key!r}")
                completed.add(key)
        return completed

    def _ensure_csv_header(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if self.csv_path.exists() and self.csv_path.stat().st_size:
            return
        with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(CSV_FIELDS)
            handle.flush()
            os.fsync(handle.fileno())

    @property
    def completed_keys(self) -> frozenset[str]:
        return frozenset(self._completed)

    def is_completed(self, case_key: str) -> bool:
        return _normalize_case_key(case_key) in self._completed

    def append_success(
        self,
        case_key: str,
        case_metadata: Mapping[str, Any],
        metrics: WanMetrics,
    ) -> None:
        """Append one formal row after enforcing the strict success invariant."""

        key = _normalize_case_key(case_key)
        if not metrics.strict_success:
            raise ValueError(
                "formal WAN CSV rows require every configured request to complete "
                "with at least one output reference"
            )
        expected_prompts = _metadata_value(case_metadata, "num_prompts")
        if expected_prompts != "":
            try:
                expected_count = int(expected_prompts)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid num_prompts in case metadata: {expected_prompts!r}"
                ) from exc
            if expected_count != metrics.total_requests:
                raise ValueError(
                    "completed request count does not match configured num_prompts: "
                    f"{metrics.total_requests} != {expected_count}"
                )

        metadata_json = json.dumps(
            dict(case_metadata),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
        row = (
            key,
            _metadata_value(case_metadata, "case_name", "display_name", "deployment_name"),
            _metadata_value(case_metadata, "model_path"),
            _metadata_value(case_metadata, "workload_key", "workload"),
            _metadata_value(case_metadata, "width"),
            _metadata_value(case_metadata, "height"),
            _metadata_value(case_metadata, "num_frames"),
            _metadata_value(case_metadata, "num_inference_steps"),
            _metadata_value(case_metadata, "fps"),
            _metadata_value(case_metadata, "seed"),
            _metadata_value(case_metadata, "num_prompts"),
            _metadata_value(case_metadata, "request_rate"),
            _metadata_value(case_metadata, "max_concurrency"),
            _metadata_value(case_metadata, "num_outputs_per_prompt"),
            metrics.duration_s,
            metrics.total_requests,
            metrics.completed_requests,
            metrics.failed_requests,
            metrics.completed_outputs,
            metrics.request_throughput_req_s,
            metrics.output_throughput_outputs_s,
            metrics.mean_latency_s,
            metrics.median_latency_s,
            metrics.p50_latency_s,
            metrics.p90_latency_s,
            metrics.p95_latency_s,
            metrics.p99_latency_s,
            metadata_json,
        )

        with self._lock:
            if key in self._completed:
                raise ValueError(f"refusing duplicate WAN case_key: {key!r}")
            self._ensure_csv_header()
            with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
            self._completed.add(key)

    def append_failure(self, payload: Mapping[str, Any]) -> None:
        """Append an auditable failure without creating the formal CSV."""

        record = dict(payload)
        record.setdefault("timestamp", iso_now())
        self.failures_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.failures_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=_json_default,
                    )
                    + "\n"
                )
                handle.flush()
                os.fsync(handle.fileno())

    @staticmethod
    def write_request_records(path: Path, results: Iterable[Any]) -> None:
        write_request_records(path, results)

    @staticmethod
    def write_summary(path: Path, benchmark_result: Any) -> None:
        write_summary(path, benchmark_result)


# Concise alias for callers that import the writer from the WAN-specific module.
ResultWriter = WanResultWriter


__all__ = [
    "CSV_FIELDS",
    "ResultWriter",
    "WanResultWriter",
    "write_request_records",
    "write_summary",
]
