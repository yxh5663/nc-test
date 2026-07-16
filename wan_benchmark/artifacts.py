"""Deterministic artifact paths for WAN image-to-video benchmark runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.naming import safe_component


@dataclass(frozen=True)
class WanArtifactPaths:
    """All files owned by one WAN deployment run."""

    root: Path
    deployment_key: str
    run_id: str
    timestamp: str

    @property
    def safe_deployment(self) -> str:
        return safe_component(self.deployment_key)

    @property
    def result_dir(self) -> Path:
        return self.root / "results" / self.safe_deployment

    @property
    def csv_path(self) -> Path:
        return self.result_dir / f"{self.safe_deployment}_{self.timestamp}.csv"

    @property
    def failures_path(self) -> Path:
        return self.result_dir / f"{self.run_id}_failures.jsonl"

    @property
    def server_log_dir(self) -> Path:
        return self.root / "logs" / "server" / self.safe_deployment

    @property
    def server_log_path(self) -> Path:
        return self.server_log_dir / f"{self.run_id}_server.log"

    @property
    def benchmark_log_dir(self) -> Path:
        return self.root / "logs" / "benchmark" / self.safe_deployment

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

    @property
    def output_dir(self) -> Path:
        return self.root / "outputs" / self.run_id

    @property
    def upload_dir(self) -> Path:
        return self.root / "inputs" / "uploads" / self.run_id

    def create_directories(self) -> None:
        for path in (
            self.result_dir,
            self.server_log_dir,
            self.benchmark_log_dir,
            self.raw_result_dir,
            self.status_path.parent,
            self.pid_path.parent,
            self.manifest_path.parent,
            self.output_dir,
            self.upload_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
