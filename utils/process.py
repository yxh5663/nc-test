"""Strictly scoped child-process lifecycle management."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Mapping, Sequence

from utils.naming import iso_now
from utils.status import atomic_write_json


class ProcessError(RuntimeError):
    """Raised when a managed process cannot be started or stopped safely."""


@dataclass
class ManagedProcess:
    process: subprocess.Popen[bytes]
    pid: int
    pgid: int
    command: tuple[str, ...]
    log_path: Path
    log_handle: IO[bytes]
    start_time: str

    @property
    def alive(self) -> bool:
        return self.process.poll() is None


class ProcessManager:
    def __init__(self, pid_path: Path) -> None:
        self.pid_path = pid_path
        self.managed: ManagedProcess | None = None

    def start(
        self,
        command: Sequence[str],
        *,
        log_path: Path,
        env: Mapping[str, str],
        cwd: Path,
        metadata: Mapping[str, object],
    ) -> ManagedProcess:
        if self.managed is not None and self.managed.alive:
            raise ProcessError("已有本任务管理的服务进程正在运行")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("ab", buffering=0)
        creationflags = 0
        start_new_session = os.name != "nt"
        if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            process = subprocess.Popen(
                list(command),
                cwd=str(cwd),
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=start_new_session,
                creationflags=creationflags,
            )
        except Exception:
            log_handle.close()
            raise
        try:
            pgid = os.getpgid(process.pid) if os.name != "nt" else process.pid
        except OSError:
            process.terminate()
            log_handle.close()
            raise ProcessError("服务启动后无法获取 PGID")
        record = ManagedProcess(
            process=process,
            pid=process.pid,
            pgid=pgid,
            command=tuple(command),
            log_path=log_path,
            log_handle=log_handle,
            start_time=iso_now(),
        )
        self.managed = record
        atomic_write_json(
            self.pid_path,
            {
                **dict(metadata),
                "pid": record.pid,
                "pgid": record.pgid,
                "command": list(record.command),
                "log_path": str(record.log_path),
                "start_time": record.start_time,
                "status": "running",
            },
        )
        return record

    def stop(self, timeout_s: float) -> int | None:
        record = self.managed
        if record is None:
            return None
        try:
            if os.name != "nt":
                if record.pgid == os.getpgrp():
                    raise ProcessError("拒绝终止主控程序自身的进程组")

                def group_alive() -> bool:
                    try:
                        os.killpg(record.pgid, 0)
                    except ProcessLookupError:
                        return False
                    except PermissionError:
                        return True
                    return True

                if group_alive():
                    os.killpg(record.pgid, signal.SIGTERM)
                    deadline = time.monotonic() + timeout_s
                    while group_alive() and time.monotonic() < deadline:
                        if record.process.poll() is None:
                            try:
                                record.process.wait(timeout=0.1)
                            except subprocess.TimeoutExpired:
                                pass
                        else:
                            time.sleep(0.1)
                    if group_alive():
                        os.killpg(record.pgid, signal.SIGKILL)
                if record.process.poll() is None:
                    try:
                        record.process.wait(timeout=max(1.0, min(10.0, timeout_s)))
                    except subprocess.TimeoutExpired:
                        record.process.kill()
                        record.process.wait(timeout=5)
            elif record.alive:
                try:
                    record.process.terminate()
                    record.process.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    record.process.kill()
                    record.process.wait(timeout=max(1.0, min(10.0, timeout_s)))
            return record.process.returncode
        finally:
            record.log_handle.close()
            atomic_write_json(
                self.pid_path,
                {
                    "pid": record.pid,
                    "pgid": record.pgid,
                    "command": list(record.command),
                    "log_path": str(record.log_path),
                    "start_time": record.start_time,
                    "stop_time": iso_now(),
                    "return_code": record.process.returncode,
                    "status": "stopped",
                },
            )
            self.managed = None


def pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
