"""Timeout-aware, cancellable benchmark subprocess execution."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass(frozen=True)
class BenchmarkExecution:
    command: tuple[str, ...]
    return_code: int
    duration_s: float
    timed_out: bool
    cancelled: bool
    log_path: Path


def _terminate_process(process: subprocess.Popen[str], grace_s: float = 5.0) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=grace_s)
    except ProcessLookupError:
        pass


class BenchmarkRunner:
    def __init__(self, *, stream_output: bool, timeout_s: float) -> None:
        self.stream_output = stream_output
        self.timeout_s = timeout_s

    def run(
        self,
        command: Sequence[str],
        *,
        log_path: Path,
        env: Mapping[str, str],
        cwd: Path,
        cancel_event: threading.Event,
    ) -> BenchmarkExecution:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=os.name != "nt",
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP
                if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP")
                else 0
            ),
        )

        def copy_output() -> None:
            assert process.stdout is not None
            with process.stdout, log_path.open("w", encoding="utf-8", newline="") as handle:
                for line in process.stdout:
                    handle.write(line)
                    handle.flush()
                    if self.stream_output:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                handle.flush()
                os.fsync(handle.fileno())

        reader = threading.Thread(target=copy_output, name="benchmark-output", daemon=True)
        reader.start()
        timed_out = False
        cancelled = False
        deadline = started + self.timeout_s
        try:
            while process.poll() is None:
                if cancel_event.is_set():
                    cancelled = True
                    _terminate_process(process)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    _terminate_process(process)
                    break
                time.sleep(0.1)
            return_code = process.wait()
        finally:
            reader.join(timeout=10)
            if reader.is_alive():
                _terminate_process(process)
        return BenchmarkExecution(
            command=tuple(command),
            return_code=return_code,
            duration_s=time.monotonic() - started,
            timed_out=timed_out,
            cancelled=cancelled,
            log_path=log_path,
        )
