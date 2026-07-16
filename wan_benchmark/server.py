"""SGLang diffusion server command construction and readiness checks."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

from adapters.base import (
    CapabilityError,
    CliCapabilities,
    validate_extra_arguments,
)
from utils.process import ManagedProcess

from wan_benchmark.artifacts import WanArtifactPaths


LOGGER = logging.getLogger(__name__)


class WanServerStartupError(RuntimeError):
    """Raised when the WAN service cannot become fully ready."""


class WanRunCancelled(RuntimeError):
    """Raised when cancellation is requested during startup."""


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_FATAL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("cuda_oom", "CUDA out of memory"),
    ("hip_oom", "HIP out of memory"),
    ("gpu_count", "invalid device ordinal"),
    ("distributed", "NCCL error"),
    ("distributed", "RCCL error"),
    ("startup_traceback", "Traceback (most recent call last)"),
)


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _tail_text(path: Path, limit: int = 512 * 1024) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


class WanServerAdapter:
    def __init__(
        self,
        config: Any,
        deployment: Any,
        port: int,
        paths: WanArtifactPaths,
    ) -> None:
        self.config = config
        self.deployment = deployment
        self.port = port
        self.paths = paths
        self._capabilities: CliCapabilities | None = None

    @property
    def base_url(self) -> str:
        return f"http://{_url_host(self.config.client_host)}:{self.port}"

    def probe_capabilities(self) -> CliCapabilities:
        self._capabilities = CliCapabilities.probe(
            self.config.server_command,
            env=self.config.runtime_environment(),
            cwd=self.config.config_path.parent,
        )
        return self._capabilities

    def _resolve_option(self, candidates: Iterable[str]) -> str:
        candidate_list = tuple(candidates)
        capabilities = self._capabilities
        if capabilities is None or not capabilities.available:
            return candidate_list[0]
        option = capabilities.resolve(candidate_list)
        if option is None:
            raise CapabilityError(
                "当前 sglang serve 不支持所需 WAN 参数之一: "
                + "/".join(candidate_list)
            )
        return option

    def build_command(self) -> list[str]:
        command = list(self.config.server_command)

        def add(candidates: tuple[str, ...], value: object | None = None) -> None:
            command.append(self._resolve_option(candidates))
            if value is not None:
                command.append(str(value))

        add(("--model-path",), self.deployment.model_path)
        add(("--num-gpus",), self.deployment.num_gpus)
        add(("--sp-degree",), self.deployment.sp_degree)
        add(("--ulysses-degree",), self.deployment.ulysses_degree)
        add(("--ring-degree",), self.deployment.ring_degree)
        add(
            ("--enable-cfg-parallel",),
            "true" if self.deployment.cfg_parallel else "false",
        )
        add(
            ("--use-fsdp-inference",),
            "true" if self.deployment.fsdp_inference else "false",
        )
        add(("--host",), self.config.server_host)
        add(("--port",), self.port)
        add(("--output-path",), self.paths.output_dir)
        add(("--input-save-path",), self.paths.upload_dir)
        validate_extra_arguments(
            self.deployment.server_extra_args, self._capabilities
        )
        command.extend(self.deployment.server_extra_args)
        return command

    def _health_ok(self) -> bool:
        request = urllib.request.Request(
            f"{self.base_url}/health",
            headers={"Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                response.read(1024)
                return 200 <= int(response.status) < 300
        except (OSError, urllib.error.URLError, TimeoutError):
            return False

    @staticmethod
    def scan_fatal_error(log_path: Path) -> tuple[str, str] | None:
        text = _ANSI_ESCAPE.sub("", _tail_text(log_path))
        lower = text.lower()
        for category, pattern in _FATAL_PATTERNS:
            index = lower.rfind(pattern.lower())
            if index >= 0:
                detail = text[max(0, index - 250) : index + 1000].strip()
                return category, detail
        return None

    def wait_until_ready(
        self,
        process: ManagedProcess,
        *,
        cancel_event: threading.Event,
    ) -> None:
        deadline = time.monotonic() + self.config.startup_timeout_s
        stable_health = 0
        ready_marker_seen = not bool(self.config.ready_log_marker)
        last_progress_log = 0.0
        while time.monotonic() < deadline:
            if cancel_event.is_set():
                raise WanRunCancelled("等待 WAN 服务就绪时收到取消信号")
            return_code = process.process.poll()
            tail = _ANSI_ESCAPE.sub("", _tail_text(process.log_path))
            if self.config.ready_log_marker and self.config.ready_log_marker in tail:
                ready_marker_seen = True
            if return_code is not None:
                detail = tail[-3000:].strip()
                suffix = f"\n服务日志末尾:\n{detail}" if detail else ""
                raise WanServerStartupError(
                    f"WAN 服务进程提前退出，return_code={return_code}{suffix}"
                )
            fatal = self.scan_fatal_error(process.log_path)
            if fatal is not None and not ready_marker_seen:
                category, detail = fatal
                raise WanServerStartupError(
                    f"WAN 服务启动日志出现明确错误 [{category}]:\n{detail}"
                )
            stable_health = stable_health + 1 if self._health_ok() else 0
            if (
                ready_marker_seen
                and stable_health >= self.config.health_stable_count
            ):
                LOGGER.info(
                    "WAN 服务已完整就绪: health_stable=%s, ready_marker=%s",
                    stable_health,
                    ready_marker_seen,
                )
                return
            now = time.monotonic()
            if now - last_progress_log >= 30:
                LOGGER.info(
                    "等待 WAN 服务完整就绪: health=%s/%s, ready_marker=%s",
                    stable_health,
                    self.config.health_stable_count,
                    ready_marker_seen,
                )
                last_progress_log = now
            cancel_event.wait(self.config.health_check_interval_s)
        raise WanServerStartupError(
            "WAN 服务启动超时，"
            f"未同时满足 health 稳定和日志标志 {self.config.ready_log_marker!r}"
        )

    def model_info(self) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/v1/model_info",
            headers={"Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError):
            return {}
        return payload if isinstance(payload, dict) else {}
