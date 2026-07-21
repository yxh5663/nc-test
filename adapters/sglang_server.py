"""SGLang server command, readiness, warmup and log-error detection."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from adapters.base import (
    CapabilityError,
    CliCapabilities,
    ServerAdapter,
    option_names,
    validate_extra_arguments,
)
from utils.config import AppConfig, ModelConfig
from utils.process import ManagedProcess


LOGGER = logging.getLogger(__name__)


class ServerStartupError(RuntimeError):
    """Raised when the model server fails or never becomes fully usable."""


FATAL_LOG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cuda_oom", re.compile(r"CUDA.*out of memory|CUDA OOM", re.IGNORECASE)),
    ("hip_oom", re.compile(r"HIP.*out of memory|HIP OOM", re.IGNORECASE)),
    ("kv_cache", re.compile(r"(?:KV|key.?value) cache.*(?:insufficient|not enough|failed)", re.IGNORECASE)),
    ("model_path", re.compile(r"model (?:path|directory).*(?:not found|does not exist)", re.IGNORECASE)),
    ("weights", re.compile(r"(?:weight|checkpoint).*(?:load|loading).*(?:failed|error)", re.IGNORECASE)),
    ("tokenizer", re.compile(r"tokenizer.*(?:failed|error|not found)", re.IGNORECASE)),
    ("argument", re.compile(r"unrecognized arguments?|unknown option", re.IGNORECASE)),
    ("gpu_count", re.compile(r"(?:not enough|insufficient).*(?:GPU|device)", re.IGNORECASE)),
    ("collective", re.compile(r"(?:NCCL|RCCL).*(?:error|failed|failure)", re.IGNORECASE)),
    ("worker", re.compile(r"worker.*(?:crashed|exited unexpectedly|fatal)", re.IGNORECASE)),
    ("port", re.compile(r"address already in use|port .* already.*(?:used|bound)", re.IGNORECASE)),
)


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


class SGLangServerAdapter(ServerAdapter):
    def __init__(self, config: AppConfig, model: ModelConfig, port: int) -> None:
        self.config = config
        self.model = model
        self.port = port
        self.capabilities: CliCapabilities | None = None

    def probe_capabilities(self) -> CliCapabilities:
        self.capabilities = CliCapabilities.probe(
            self.config.sglang_server_command,
            env=self.config.runtime_environment(),
            cwd=self.config.config_path.parent,
        )
        return self.capabilities

    def _add_option(
        self,
        command: list[str],
        candidates: Sequence[str],
        value: str | int | float | None = None,
        *,
        required: bool = True,
        description: str,
    ) -> None:
        capabilities = self.capabilities
        option = (
            capabilities.resolve(candidates) if capabilities is not None else candidates[0]
        )
        if option is None:
            if required:
                raise CapabilityError(
                    f"当前 SGLang 服务 CLI 不支持 {description}: {' / '.join(candidates)}"
                )
            return
        command.append(option)
        if value is not None:
            command.append(str(value))

    def build_command(self) -> list[str]:
        command = list(self.config.sglang_server_command)
        extra_options = option_names(self.model.extra_args)
        validate_extra_arguments(self.model.extra_args, self.capabilities)

        self._add_option(
            command, ("--model-path", "--model"), self.model.model_path, description="模型路径"
        )
        inferred_name = Path(self.model.model_path.rstrip("/\\")).name
        if self.model.served_model_name != inferred_name:
            self._add_option(
                command,
                ("--served-model-name",),
                self.model.served_model_name,
                description="served model name",
            )
        self._add_option(
            command,
            ("--tp", "--tp-size", "--tensor-parallel-size"),
            self.model.tp,
            description="TP",
        )
        self._add_option(
            command,
            ("--pp-size", "--pp"),
            self.model.pp,
            required=self.model.pp != 1,
            description="PP",
        )
        self._add_option(
            command,
            ("--dp-size", "--dp"),
            self.model.dp,
            required=self.model.dp != 1,
            description="DP",
        )
        self._add_option(
            command,
            ("--ep-size", "--expert-parallel-size"),
            self.model.ep,
            required=self.model.ep != 1,
            description="EP",
        )
        self._add_option(command, ("--host",), self.config.server_host, description="host")
        self._add_option(command, ("--port",), self.port, description="port")
        if extra_options.isdisjoint(
            {"--mem-fraction-static", "--gpu-memory-utilization"}
        ):
            self._add_option(
                command,
                ("--mem-fraction-static", "--gpu-memory-utilization"),
                self.config.gpu_memory_fraction,
                description="GPU memory fraction",
            )
        if self.config.max_model_len is not None and extra_options.isdisjoint(
            {"--context-length", "--max-model-len"}
        ):
            self._add_option(
                command,
                ("--context-length", "--max-model-len"),
                self.config.max_model_len,
                description="max model length",
            )
        if self.model.reasoning_parser:
            self._add_option(
                command,
                ("--reasoning-parser",),
                self.model.reasoning_parser,
                description="reasoning parser",
            )
        if self.model.tool_call_parser:
            self._add_option(
                command,
                ("--tool-call-parser",),
                self.model.tool_call_parser,
                description="tool call parser",
            )
        if self.config.enable_speculative:
            if "--speculative-algorithm" not in extra_options:
                self._add_option(
                    command,
                    ("--speculative-algorithm",),
                    self.config.speculative_algorithm,
                    description="speculative algorithm",
                )
            for candidates, value, description in (
                (("--speculative-num-steps",), self.config.speculative_num_steps, "speculative steps"),
                (("--speculative-eagle-topk",), self.config.speculative_eagle_topk, "speculative top-k"),
                (("--speculative-num-draft-tokens",), self.config.speculative_num_draft_tokens, "draft tokens"),
            ):
                if value is not None and candidates[0] not in extra_options:
                    self._add_option(command, candidates, value, description=description)
        if self.config.enable_symm_mem and "--enable-symm-mem" not in extra_options:
            self._add_option(
                command, ("--enable-symm-mem",), description="symmetric memory"
            )
        if self.config.disable_radix_cache and "--disable-radix-cache" not in extra_options:
            self._add_option(
                command, ("--disable-radix-cache",), description="disable radix cache"
            )
        if (
            self.config.cuda_graph_max_bs is not None
            and extra_options.isdisjoint(
                {"--cuda-graph-max-bs", "--cuda-graph-max-bs-decode"}
            )
        ):
            self._add_option(
                command,
                ("--cuda-graph-max-bs", "--cuda-graph-max-bs-decode"),
                self.config.cuda_graph_max_bs,
                description="CUDA Graph max batch size",
            )
        if self.config.dtype and "--dtype" not in extra_options:
            self._add_option(command, ("--dtype",), self.config.dtype, description="dtype")
        if self.config.quantization and "--quantization" not in extra_options:
            self._add_option(
                command,
                ("--quantization",),
                self.config.quantization,
                description="quantization",
            )
        if self.config.trust_remote_code and "--trust-remote-code" not in extra_options:
            self._add_option(
                command, ("--trust-remote-code",), description="trust remote code"
            )
        if self.config.chat_template and "--chat-template" not in extra_options:
            self._add_option(
                command,
                ("--chat-template",),
                self.config.chat_template,
                description="chat template",
            )
        command.extend(self.model.extra_args)
        return command

    @property
    def base_url(self) -> str:
        return f"http://{_url_host(self.config.client_host)}:{self.port}"

    def _http_json(
        self,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_s: float = 10,
    ) -> tuple[int, Any]:
        data = None
        headers = {"Accept": "application/json"}
        method = "GET"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            method = "POST"
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                body = response.read().decode("utf-8", errors="replace")
                try:
                    decoded: Any = json.loads(body) if body else {}
                except json.JSONDecodeError:
                    decoded = body
                return int(response.status), decoded
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                return int(exc.code), json.loads(body)
            except json.JSONDecodeError:
                return int(exc.code), body

    def _health_ok(self) -> bool:
        health_ok = False
        for endpoint in ("/health", "/health_generate"):
            try:
                status, _ = self._http_json(endpoint, timeout_s=5)
            except (OSError, TimeoutError, urllib.error.URLError):
                continue
            if 200 <= status < 300:
                health_ok = True
                break
        if not health_ok:
            return False
        try:
            status, payload = self._http_json("/v1/models", timeout_s=5)
        except (OSError, TimeoutError, urllib.error.URLError):
            return False
        if not (200 <= status < 300) or not isinstance(payload, dict):
            return False
        models = payload.get("data")
        if not isinstance(models, list) or not models:
            return False
        ids = {
            str(item.get("id"))
            for item in models
            if isinstance(item, dict) and item.get("id") is not None
        }
        acceptable_ids = {
            self.model.served_model_name,
            self.model.model_path,
            Path(self.model.model_path.rstrip("/\\")).name,
        }
        return bool(ids & acceptable_ids)

    def _generate_once(self, timeout_s: float = 30) -> dict[str, Any]:
        attempts = (
            (
                "/v1/chat/completions",
                {
                    "model": self.model.served_model_name,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 2,
                    "temperature": 0,
                    "stream": False,
                },
            ),
            (
                "/v1/completions",
                {
                    "model": self.model.served_model_name,
                    "prompt": "Reply with OK:",
                    "max_tokens": 2,
                    "temperature": 0,
                    "stream": False,
                },
            ),
        )
        errors: list[str] = []
        for path, payload in attempts:
            try:
                status, response = self._http_json(
                    path, payload=payload, timeout_s=timeout_s
                )
            except (OSError, TimeoutError, urllib.error.URLError) as exc:
                errors.append(f"{path}: {exc}")
                continue
            if not 200 <= status < 300 or not isinstance(response, dict):
                errors.append(f"{path}: HTTP {status}: {response!r}")
                continue
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                errors.append(f"{path}: 响应缺少 choices")
                continue
            first = choices[0] if isinstance(choices[0], dict) else {}
            content = first.get("text")
            if content is None and isinstance(first.get("message"), dict):
                content = first["message"].get("content")
            if isinstance(content, str) and content:
                return response
            errors.append(f"{path}: 未返回有效生成内容")
        raise ServerStartupError("最小生成请求失败: " + "; ".join(errors))

    @staticmethod
    def scan_fatal_error(log_path: Path) -> tuple[str, str] | None:
        try:
            with log_path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 2 * 1024 * 1024))
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        for error_type, pattern in FATAL_LOG_PATTERNS:
            match = pattern.search(text)
            if match:
                line_start = text.rfind("\n", 0, match.start()) + 1
                line_end = text.find("\n", match.end())
                if line_end < 0:
                    line_end = len(text)
                return error_type, text[line_start:line_end].strip()
        return None

    def wait_until_ready(
        self,
        process: ManagedProcess,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.config.startup_timeout_s
        stable = 0
        last_message = "等待 HTTP 服务"
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("健康检查被取消")
            return_code = process.process.poll()
            if return_code is not None:
                fatal = self.scan_fatal_error(process.log_path)
                detail = f"; {fatal[0]}: {fatal[1]}" if fatal else ""
                raise ServerStartupError(f"服务进程提前退出，return_code={return_code}{detail}")
            fatal = self.scan_fatal_error(process.log_path)
            if fatal:
                raise ServerStartupError(f"服务日志检测到 {fatal[0]}: {fatal[1]}")
            try:
                healthy = self._health_ok()
            except Exception as exc:  # a malformed transient response is not fatal
                healthy = False
                last_message = str(exc)
            if healthy:
                stable += 1
                last_message = f"健康检查连续成功 {stable}/{self.config.health_stable_count}"
                if stable >= self.config.health_stable_count:
                    response = self._generate_once(
                        timeout_s=min(60.0, self.config.request_timeout_s)
                    )
                    return response
            else:
                stable = 0
            LOGGER.info(last_message)
            time.sleep(self.config.health_check_interval_s)
        raise ServerStartupError(
            f"服务在 {self.config.startup_timeout_s:g}s 内未完全就绪: {last_message}"
        )

    def warmup(
        self,
        log_path: Path,
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", newline="\n") as handle:
            for index in range(self.config.warmup_requests):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("预热被取消")
                started = time.monotonic()
                response = self._generate_once(
                    timeout_s=min(60.0, self.config.request_timeout_s)
                )
                record = {
                    "request": index + 1,
                    "elapsed_s": time.monotonic() - started,
                    "response": response,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("预热被取消")
