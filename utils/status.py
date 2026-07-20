"""Atomic JSON status and manifest persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from utils.naming import iso_now


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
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


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 JSON 文件 {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON 顶层必须是对象: {path}")
    return payload


@dataclass
class RunStatus:
    run_id: str
    model: str
    stage: str = "validating"
    current_case: dict[str, Any] | None = None
    completed_cases: int = 0
    failed_cases: int = 0
    skipped_cases: int = 0
    total_cases: int = 0
    server_pid: int = 0
    server_pgid: int = 0
    start_time: str = field(default_factory=iso_now)
    update_time: str = field(default_factory=iso_now)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StatusStore:
    VALID_STAGES = {
        "validating",
        "starting",
        "health_check",
        "warming_up",
        "benchmarking",
        "stopping",
        "completed",
        "failed",
        "cancelled",
    }

    def __init__(self, path: Path, status: RunStatus) -> None:
        self.path = path
        self.status = status

    def update(self, *, stage: str | None = None, **changes: Any) -> None:
        if stage is not None:
            if stage not in self.VALID_STAGES:
                raise ValueError(f"未知任务阶段: {stage}")
            self.status.stage = stage
        for key, value in changes.items():
            if not hasattr(self.status, key):
                raise AttributeError(f"RunStatus 不存在字段 {key!r}")
            setattr(self.status, key, value)
        self.status.update_time = iso_now()
        atomic_write_json(self.path, self.status.to_dict())

    def increment_completed(self) -> None:
        self.update(completed_cases=self.status.completed_cases + 1)

    def increment_failed(self) -> None:
        self.update(failed_cases=self.status.failed_cases + 1)

    def increment_skipped(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("skipped count must be non-negative")
        self.update(skipped_cases=self.status.skipped_cases + count)
