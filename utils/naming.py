"""Filesystem-safe names and deterministic artifact paths."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


_UNSAFE = re.compile(r"[^\w.-]+", flags=re.UNICODE)
_DASHES = re.compile(r"[-_.]{2,}")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


def safe_component(value: str, *, fallback: str = "unnamed", max_length: int = 120) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip()
    normalized = _UNSAFE.sub("-", normalized)
    normalized = _DASHES.sub("-", normalized).strip(" .-_")
    if not normalized:
        normalized = fallback
    if normalized.upper() in _WINDOWS_RESERVED:
        normalized = f"_{normalized}"
    return normalized[:max_length].rstrip(" .-_") or fallback


def local_timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d-%H-%M-%S")


def iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def make_run_id(model_name: str, timestamp: str | None = None) -> str:
    stamp = timestamp or local_timestamp()
    return f"{safe_component(model_name)}_{stamp}"


def benchmark_stem(
    model_name: str,
    parallel_mode: str,
    request_rate: str,
    concurrency: int,
    input_len: int,
    output_len: int,
    timestamp: str,
) -> str:
    rate = safe_component(request_rate, fallback="inf")
    return (
        f"{safe_component(model_name)}_{parallel_mode}_R{rate}_C{concurrency}_"
        f"IN{input_len}_OUT{output_len}_{timestamp}"
    )


@dataclass(frozen=True)
class ArtifactPaths:
    root: Path
    model_name: str
    run_id: str
    timestamp: str

    @property
    def safe_model(self) -> str:
        return safe_component(self.model_name)

    @property
    def result_dir(self) -> Path:
        return self.root / "results" / self.safe_model

    @property
    def csv_path(self) -> Path:
        return self.result_dir / f"{self.safe_model}_{self.timestamp}.csv"

    @property
    def failures_path(self) -> Path:
        return self.result_dir / f"{self.run_id}_failures.jsonl"

    @property
    def server_log_dir(self) -> Path:
        return self.root / "logs" / "server" / self.safe_model

    @property
    def benchmark_log_dir(self) -> Path:
        return self.root / "logs" / "benchmark" / self.safe_model

    @property
    def raw_result_dir(self) -> Path:
        return self.benchmark_log_dir / "raw"

    @property
    def status_path(self) -> Path:
        return self.root / "runtime" / "status" / f"{self.run_id}.json"

    @property
    def pid_path(self) -> Path:
        return self.root / "runtime" / "pids" / f"{self.run_id}.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifests" / f"{self.run_id}.json"

    @property
    def config_snapshot_path(self) -> Path:
        return self.root / "manifests" / f"{self.run_id}_config.sh"

    def create_directories(self) -> None:
        for path in (
            self.result_dir,
            self.server_log_dir,
            self.benchmark_log_dir,
            self.raw_result_dir,
            self.status_path.parent,
            self.pid_path.parent,
            self.manifest_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)
