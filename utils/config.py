"""Load and validate the Bash configuration without duplicating its values."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from utils.naming import safe_component


class ConfigError(ValueError):
    """Raised when config.sh contains an invalid or incompatible value."""


COMPATIBILITY_SCHEMA_VERSION = 3


@dataclass(frozen=True, order=True)
class BenchmarkCase:
    input_len: int
    output_len: int
    request_rate: str
    max_concurrency: int
    num_prompts: int

    @property
    def key(self) -> tuple[int, int, str, int, int]:
        return (
            self.input_len,
            self.output_len,
            normalize_request_rate(self.request_rate),
            self.max_concurrency,
            self.num_prompts,
        )

    @property
    def round_key(self) -> tuple[int, int, str]:
        """Group the concurrency sweep for one IO pair and request rate."""

        return (
            self.input_len,
            self.output_len,
            normalize_request_rate(self.request_rate),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.input_len,
            "output": self.output_len,
            "request_rate": self.request_rate,
            "max_concurrency": self.max_concurrency,
            "num_prompts": self.num_prompts,
        }


@dataclass(frozen=True)
class LatencyEarlyStopConfig:
    """Mean-latency thresholds used to prune a concurrency sweep."""

    enabled: bool
    operator: str
    metrics: tuple[str, ...]
    mean_ttft_ms: float | None
    mean_tpot_ms: float | None
    mean_itl_ms: float | None

    def threshold_for(self, metric: str) -> float | None:
        return {
            "ttft": self.mean_ttft_ms,
            "tpot": self.mean_tpot_ms,
            "itl": self.mean_itl_ms,
        }.get(metric)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "operator": self.operator,
            "metrics": list(self.metrics),
            "mean_ttft_ms": self.mean_ttft_ms,
            "mean_tpot_ms": self.mean_tpot_ms,
            "mean_itl_ms": self.mean_itl_ms,
        }


@dataclass(frozen=True)
class ModelConfig:
    key: str
    display_name: str
    model_path: str
    tokenizer_path: str
    served_model_name: str
    tp: int
    pp: int
    dp: int
    ep: int
    reasoning_parser: str
    tool_call_parser: str
    extra_args: tuple[str, ...]

    @property
    def parallel_mode(self) -> str:
        return f"DP{self.dp}_PP{self.pp}_TP{self.tp}_EP{self.ep}"

    @property
    def gpu_count(self) -> int:
        """Return the physical GPU/DCU ranks used by the parallel topology.

        Expert parallelism reuses the TP/DP ranks instead of allocating an
        additional, independent set of devices, so EP is intentionally not
        multiplied here. SGLang DP-attention also reuses TP ranks for data
        parallel attention instead of launching ``dp`` independent TP groups.
        """

        option_names = {
            argument.split("=", 1)[0]
            for argument in self.extra_args
            if argument.startswith("--")
        }
        data_parallel_groups = (
            1 if "--enable-dp-attention" in option_names else self.dp
        )
        return self.tp * self.pp * data_parallel_groups

    def compatibility_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "model_path": self.model_path,
            "tokenizer_path": self.tokenizer_path,
            "served_model_name": self.served_model_name,
            "tp": self.tp,
            "pp": self.pp,
            "dp": self.dp,
            "ep": self.ep,
            "gpu_count": self.gpu_count,
            "reasoning_parser": self.reasoning_parser,
            "tool_call_parser": self.tool_call_parser,
            "extra_args": list(self.extra_args),
        }


@dataclass(frozen=True)
class AppConfig:
    config_path: Path
    artifact_root: Path
    models: tuple[ModelConfig, ...]
    framework: str
    gpu_backend: str
    gpu_visible_devices: str
    gpu_memory_fraction: float
    pytorch_alloc_conf: str
    extra_env_vars: tuple[tuple[str, str], ...]
    runtime_id: str
    server_host: str
    client_host: str
    port: int
    auto_find_port: bool
    max_model_len: int | None
    startup_timeout_s: float
    health_check_interval_s: float
    health_stable_count: int
    request_timeout_s: float
    stop_timeout_s: float
    warmup_requests: int
    enable_speculative: bool
    speculative_algorithm: str
    speculative_num_steps: int | None
    speculative_eagle_topk: int | None
    speculative_num_draft_tokens: int | None
    enable_symm_mem: bool
    disable_radix_cache: bool
    cuda_graph_max_bs: int | None
    dtype: str
    quantization: str
    trust_remote_code: bool
    chat_template: str
    benchmark_backend: str
    dataset_name: str
    random_range_ratio: float
    ignore_eos: bool
    seed: int
    stream_output: bool
    test_io_pairs: tuple[tuple[int, int], ...]
    request_rates: tuple[str, ...]
    max_concurrencies: tuple[int, ...]
    num_prompts_mode: str
    num_prompts_fixed: int
    num_prompts_multiplier: int
    latency_early_stop: LatencyEarlyStopConfig
    fail_fast: bool
    resume: bool
    sglang_server_command: tuple[str, ...]
    sglang_benchmark_command: tuple[str, ...]
    vllm_server_command: tuple[str, ...]
    vllm_benchmark_command: tuple[str, ...]

    @property
    def visible_device_ids(self) -> tuple[str, ...]:
        return tuple(
            part.strip()
            for part in self.gpu_visible_devices.split(",")
            if part.strip()
        )

    def cases(self) -> tuple[BenchmarkCase, ...]:
        cases: list[BenchmarkCase] = []
        for input_len, output_len in self.test_io_pairs:
            for request_rate in self.request_rates:
                for concurrency in self.max_concurrencies:
                    num_prompts = (
                        self.num_prompts_fixed
                        if self.num_prompts_mode == "fixed"
                        else concurrency * self.num_prompts_multiplier
                    )
                    cases.append(
                        BenchmarkCase(
                            input_len=input_len,
                            output_len=output_len,
                            request_rate=request_rate,
                            max_concurrency=concurrency,
                            num_prompts=num_prompts,
                        )
                    )
        keys = [case.key for case in cases]
        if len(keys) != len(set(keys)):
            raise ConfigError("测试矩阵中存在重复组合")
        return tuple(cases)

    def runtime_environment(self) -> dict[str, str]:
        env = dict(os.environ)
        for name in _RESERVED_ENV_NAMES:
            env.pop(name, None)
        env.update(self.configured_environment())
        return env

    def configured_environment(self) -> dict[str, str]:
        """Environment overrides shared by capability checks, server and benchmark."""
        env = dict(self.extra_env_vars)
        backend = self.gpu_backend.lower()
        if self.pytorch_alloc_conf:
            env["PYTORCH_ALLOC_CONF"] = self.pytorch_alloc_conf
        if backend == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = self.gpu_visible_devices
            # Compatibility alias for PyTorch releases predating PYTORCH_ALLOC_CONF.
            if self.pytorch_alloc_conf:
                env["PYTORCH_CUDA_ALLOC_CONF"] = self.pytorch_alloc_conf
        elif backend == "rocm":
            env["HIP_VISIBLE_DEVICES"] = self.gpu_visible_devices
            env["ROCR_VISIBLE_DEVICES"] = self.gpu_visible_devices
            env["GPU_DEVICE_ORDINAL"] = self.gpu_visible_devices
            # Hygon/ROCm PyTorch distributions vary in the legacy alias they keep.
            if self.pytorch_alloc_conf:
                env["PYTORCH_HIP_ALLOC_CONF"] = self.pytorch_alloc_conf
        return env

    @property
    def server_command(self) -> tuple[str, ...]:
        return (
            self.sglang_server_command
            if self.framework == "sglang"
            else self.vllm_server_command
        )

    @property
    def benchmark_command(self) -> tuple[str, ...]:
        return (
            self.sglang_benchmark_command
            if self.framework == "sglang"
            else self.vllm_benchmark_command
        )

    def manifest_environment(self) -> dict[str, Any]:
        """Return reproducible environment metadata without exposing secrets."""
        output: dict[str, Any] = {}
        for name, value in sorted(self.configured_environment().items()):
            if _is_sensitive_env_name(name):
                output[name] = {
                    "redacted": True,
                    "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                }
            else:
                output[name] = value
        return output

    def effective_server_options(self, model: ModelConfig) -> dict[str, Any]:
        """Return global server options that affect generated results.

        Framework-specific model ``extra_args`` live in ``ModelConfig`` and are
        already part of its compatibility payload.  This method captures the
        remaining global options emitted by the selected server adapter so a
        resumed run cannot mix results produced with different inference
        semantics.
        """

        extra_options = {
            argument.split("=", 1)[0]
            for argument in model.extra_args
            if argument.startswith("--")
        }
        options: dict[str, Any] = {}
        memory_options = {"--gpu-memory-utilization"}
        max_length_options = {"--max-model-len"}
        if self.framework == "sglang":
            memory_options.add("--mem-fraction-static")
            max_length_options.add("--context-length")
        if extra_options.isdisjoint(memory_options):
            options["gpu_memory_fraction"] = self.gpu_memory_fraction
        if extra_options.isdisjoint(max_length_options):
            options["max_model_len"] = self.max_model_len
        if "--dtype" not in extra_options:
            options["dtype"] = self.dtype
        if "--quantization" not in extra_options:
            options["quantization"] = self.quantization
        if "--trust-remote-code" not in extra_options:
            options["trust_remote_code"] = self.trust_remote_code
        if "--chat-template" not in extra_options:
            options["chat_template"] = self.chat_template
        if self.framework == "sglang":
            if "--enable-symm-mem" not in extra_options:
                options["enable_symm_mem"] = self.enable_symm_mem
            if "--disable-radix-cache" not in extra_options:
                options["disable_radix_cache"] = self.disable_radix_cache
            if extra_options.isdisjoint(
                {"--cuda-graph-max-bs", "--cuda-graph-max-bs-decode"}
            ):
                options["cuda_graph_max_bs"] = self.cuda_graph_max_bs
            if self.enable_speculative:
                speculative: dict[str, Any] = {}
                speculative_options = (
                    (
                        "speculative_algorithm",
                        "--speculative-algorithm",
                        self.speculative_algorithm,
                    ),
                    (
                        "speculative_num_steps",
                        "--speculative-num-steps",
                        self.speculative_num_steps,
                    ),
                    (
                        "speculative_eagle_topk",
                        "--speculative-eagle-topk",
                        self.speculative_eagle_topk,
                    ),
                    (
                        "speculative_num_draft_tokens",
                        "--speculative-num-draft-tokens",
                        self.speculative_num_draft_tokens,
                    ),
                )
                for name, option, value in speculative_options:
                    if option not in extra_options:
                        speculative[name] = value
                if speculative:
                    options["speculative"] = speculative
        return options

    def compatibility_dict(
        self,
        model: ModelConfig,
        *,
        runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": COMPATIBILITY_SCHEMA_VERSION,
            "model": model.compatibility_dict(),
            "framework": self.framework,
            "gpu_backend": self.gpu_backend,
            "gpu_visible_devices": self.gpu_visible_devices,
            "environment": self.manifest_environment(),
            "runtime_id": self.runtime_id,
            "server_command": list(self.server_command),
            "server_options": self.effective_server_options(model),
            "warmup_requests": self.warmup_requests,
            "benchmark_command": list(self.benchmark_command),
            "benchmark_backend": self.benchmark_backend,
            "dataset_name": self.dataset_name,
            "random_range_ratio": self.random_range_ratio,
            "ignore_eos": self.ignore_eos,
            "seed": self.seed,
            "cases": [case.to_dict() for case in self.cases()],
            "latency_early_stop": self.latency_early_stop.to_dict(),
        }
        if runtime is not None:
            payload["runtime"] = dict(runtime)
        return payload

    def compatibility_hash(
        self,
        model: ModelConfig,
        *,
        runtime: Mapping[str, Any] | None = None,
    ) -> str:
        payload = json.dumps(
            self.compatibility_dict(model, runtime=runtime),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def normalize_request_rate(value: str) -> str:
    stripped = value.strip().lower()
    if stripped in {"inf", "infinity", "+inf", "+infinity"}:
        return "inf"
    try:
        number = float(stripped)
    except ValueError as exc:
        raise ConfigError(f"无效 request rate: {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ConfigError(f"request rate 必须为正数或 inf: {value!r}")
    return format(number, "g")


_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_ENV_NAMES = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
        "PYTORCH_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
    }
)
_SENSITIVE_ENV_MARKERS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "AUTHORIZATION",
    "PROXY",
)


def _is_sensitive_env_name(name: str) -> bool:
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_ENV_MARKERS)


def _as_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} 必须为 true/false，当前为 {value!r}")


def _as_int(
    value: str,
    name: str,
    *,
    minimum: int = 1,
    allow_empty: bool = False,
) -> int | None:
    if allow_empty and not value.strip():
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须为整数，当前为 {value!r}") from exc
    if parsed < minimum:
        raise ConfigError(f"{name} 必须 >= {minimum}，当前为 {parsed}")
    return parsed


def _as_float(value: str, name: str, *, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须为数字，当前为 {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= minimum:
        raise ConfigError(f"{name} 必须 > {minimum}，当前为 {value!r}")
    return parsed


def _as_optional_positive_float(value: str, name: str) -> float | None:
    if not value.strip():
        return None
    return _as_float(value, name)


def _required(values: Mapping[str, str], name: str) -> str:
    value = values.get(name, "")
    if not value.strip():
        raise ConfigError(f"缺少配置项 {name}")
    return value


def _ordered_array(values: Mapping[str, str]) -> list[str]:
    def key(item: tuple[str, str]) -> tuple[int, str]:
        index = item[0]
        return (int(index), "") if index.isdigit() else (sys.maxsize, index)

    return [value for _, value in sorted(values.items(), key=key)]


def _parse_dump(data: bytes) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    scalars: dict[str, str] = {}
    arrays: dict[str, dict[str, str]] = {}
    for raw_record in data.split(b"\0"):
        if not raw_record:
            continue
        try:
            kind, name, key, value = raw_record.decode("utf-8").split("\x1f", 3)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ConfigError("config.sh 导出数据格式无效") from exc
        if kind == "S":
            scalars[name] = value
        elif kind == "A":
            arrays.setdefault(name, {})[key] = value
        else:
            raise ConfigError(f"未知配置记录类型: {kind!r}")
    return scalars, arrays


def _load_raw(config_path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    loader = Path(__file__).with_name("config_dump.sh")
    bash = _bash_executable()
    if bash is None:
        raise ConfigError("未找到可用 bash；config.sh 需要 Bash 4.3 或更高版本")
    try:
        completed = subprocess.run(
            [bash, str(loader), str(config_path)],
            check=False,
            capture_output=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise ConfigError("未找到 bash；config.sh 需要 Bash 4.3 或更高版本") from exc
    except subprocess.TimeoutExpired as exc:
        raise ConfigError("读取 config.sh 超时") from exc
    if completed.returncode != 0:
        error = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ConfigError(f"读取 config.sh 失败: {error}")
    return _parse_dump(completed.stdout)


def _bash_executable() -> str | None:
    """Prefer a real Git Bash on Windows over the WSL placeholder executable."""
    configured = os.environ.get("BASH_EXE", "").strip()
    if configured and Path(configured).is_file():
        return configured
    if os.name == "nt":
        candidates = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Git"
            / "bin"
            / "bash.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Git"
            / "usr"
            / "bin"
            / "bash.exe",
            Path(r"C:\msys64\usr\bin\bash.exe"),
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return shutil.which("bash")


def _model_value(
    arrays: Mapping[str, Mapping[str, str]],
    array_name: str,
    key: str,
    default: str = "",
) -> str:
    return arrays.get(array_name, {}).get(key, default)


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"配置文件不存在: {config_path}")
    scalars, arrays = _load_raw(config_path)

    framework = scalars.get("FRAMEWORK", "sglang").strip().lower()
    if framework not in {"sglang", "vllm"}:
        raise ConfigError(
            f"FRAMEWORK 只能是 sglang 或 vllm，当前为 {framework!r}"
        )

    model_entries = _ordered_array(arrays.get("MODELS", {}))
    if not model_entries:
        raise ConfigError("MODELS 不能为空")
    models: list[ModelConfig] = []
    for key in model_entries:
        configured_path = _model_value(arrays, "MODEL_PATHS", key)
        model_path = configured_path or (key if "/" in key or "\\" in key else "")
        if not model_path:
            raise ConfigError(f"模型 {key!r} 缺少 MODEL_PATHS 配置")
        inferred_name = Path(model_path.rstrip("/\\")).name or key
        display_name = _model_value(
            arrays, "MODEL_DISPLAY_NAMES", key, key or inferred_name
        )
        tokenizer_path = _model_value(
            arrays,
            "TOKENIZER_PATHS",
            key,
            scalars.get("TOKENIZER_PATH", "") or model_path,
        )
        served_name = _model_value(
            arrays, "SERVED_MODEL_NAMES", key, inferred_name
        )
        extra_array_name = (
            "MODEL_SGLANG_EXTRA_ARGS"
            if framework == "sglang"
            else "MODEL_VLLM_EXTRA_ARGS"
        )
        if extra_array_name in arrays:
            extra_text = _model_value(arrays, extra_array_name, key)
        else:
            # Backward-compatible fallback for configs created before framework-
            # specific extra arguments were introduced.
            extra_text = _model_value(arrays, "MODEL_EXTRA_ARGS", key)
        try:
            extra_args = tuple(shlex.split(extra_text))
        except ValueError as exc:
            raise ConfigError(
                f"模型 {key!r} 的 {extra_array_name} 无法解析: {exc}"
            ) from exc
        models.append(
            ModelConfig(
                key=key,
                display_name=display_name,
                model_path=model_path,
                tokenizer_path=tokenizer_path,
                served_model_name=served_name,
                tp=int(_as_int(_model_value(arrays, "MODEL_TP", key, "1"), "TP")),
                pp=int(_as_int(_model_value(arrays, "MODEL_PP", key, "1"), "PP")),
                dp=int(_as_int(_model_value(arrays, "MODEL_DP", key, "1"), "DP")),
                ep=int(_as_int(_model_value(arrays, "MODEL_EP", key, "1"), "EP")),
                reasoning_parser=_model_value(
                    arrays, "MODEL_REASONING_PARSER", key
                ),
                tool_call_parser=_model_value(
                    arrays, "MODEL_TOOL_CALL_PARSER", key
                ),
                extra_args=extra_args,
            )
        )

    io_pairs: list[tuple[int, int]] = []
    for pair in _ordered_array(arrays.get("TEST_IO_PAIRS", {})):
        parts = pair.split(":", 1)
        if len(parts) != 2:
            raise ConfigError(f"TEST_IO_PAIRS 格式应为 input:output: {pair!r}")
        input_len = _as_int(parts[0], "input")
        output_len = _as_int(parts[1], "output")
        io_pairs.append((int(input_len), int(output_len)))
    if not io_pairs:
        raise ConfigError("TEST_IO_PAIRS 不能为空")

    request_rates = tuple(
        normalize_request_rate(value)
        for value in _ordered_array(arrays.get("REQUEST_RATES", {}))
    )
    if not request_rates:
        raise ConfigError("REQUEST_RATES 不能为空")
    concurrencies = tuple(
        int(_as_int(value, "MAX_CONCURRENCIES"))
        for value in _ordered_array(arrays.get("MAX_CONCURRENCIES", {}))
    )
    if not concurrencies:
        raise ConfigError("MAX_CONCURRENCIES 不能为空")

    early_stop_enabled = _as_bool(
        scalars.get("EARLY_STOP_ENABLED", "false"), "EARLY_STOP_ENABLED"
    )
    early_stop_operator = scalars.get("EARLY_STOP_OPERATOR", "and").strip().lower()
    if early_stop_operator not in {"and", "or"}:
        raise ConfigError("EARLY_STOP_OPERATOR 只能是 and 或 or")
    raw_early_stop_metrics = tuple(
        item
        for item in re.split(
            r"[,\s]+", scalars.get("EARLY_STOP_METRICS", "ttft,tpot,itl").lower()
        )
        if item
    )
    if len(raw_early_stop_metrics) != len(set(raw_early_stop_metrics)):
        raise ConfigError("EARLY_STOP_METRICS 不能包含重复指标")
    supported_early_stop_metrics = ("ttft", "tpot", "itl")
    unknown_early_stop_metrics = sorted(
        set(raw_early_stop_metrics) - set(supported_early_stop_metrics)
    )
    if unknown_early_stop_metrics:
        raise ConfigError(
            "EARLY_STOP_METRICS 包含不支持的指标: "
            + ", ".join(unknown_early_stop_metrics)
        )
    early_stop_metrics = tuple(
        metric
        for metric in supported_early_stop_metrics
        if metric in raw_early_stop_metrics
    )
    if early_stop_enabled and not early_stop_metrics:
        raise ConfigError("EARLY_STOP_ENABLED=true 时 EARLY_STOP_METRICS 不能为空")
    early_stop_thresholds = {
        "ttft": _as_optional_positive_float(
            scalars.get("EARLY_STOP_MEAN_TTFT_MS", "5000"),
            "EARLY_STOP_MEAN_TTFT_MS",
        ),
        "tpot": _as_optional_positive_float(
            scalars.get("EARLY_STOP_MEAN_TPOT_MS", "50"),
            "EARLY_STOP_MEAN_TPOT_MS",
        ),
        "itl": _as_optional_positive_float(
            scalars.get("EARLY_STOP_MEAN_ITL_MS", "20"),
            "EARLY_STOP_MEAN_ITL_MS",
        ),
    }
    missing_early_stop_thresholds = [
        metric
        for metric in early_stop_metrics
        if early_stop_thresholds[metric] is None
    ]
    if early_stop_enabled and missing_early_stop_thresholds:
        raise ConfigError(
            "启用提前停止时，所选指标必须配置正数阈值: "
            + ", ".join(missing_early_stop_thresholds)
        )
    latency_early_stop = LatencyEarlyStopConfig(
        enabled=early_stop_enabled,
        operator=early_stop_operator,
        metrics=early_stop_metrics,
        mean_ttft_ms=early_stop_thresholds["ttft"],
        mean_tpot_ms=early_stop_thresholds["tpot"],
        mean_itl_ms=early_stop_thresholds["itl"],
    )

    artifact_value = scalars.get("ARTIFACT_ROOT", ".") or "."
    artifact_root = Path(artifact_value).expanduser()
    if not artifact_root.is_absolute():
        artifact_root = config_path.parent / artifact_root

    backend = scalars.get("GPU_BACKEND", "cuda").strip().lower()
    if backend == "hip":
        backend = "rocm"
    if backend not in {"cuda", "rocm", "cpu"}:
        raise ConfigError(f"不支持 GPU_BACKEND={backend!r}")
    client_host = scalars.get("CLIENT_HOST", "127.0.0.1").strip()
    if client_host in {"0.0.0.0", "::"}:
        raise ConfigError("CLIENT_HOST 不能使用通配监听地址 0.0.0.0 或 ::")
    num_prompts_mode = scalars.get("NUM_PROMPTS_MODE", "fixed").strip().lower()
    if num_prompts_mode not in {"fixed", "multiplier"}:
        raise ConfigError("NUM_PROMPTS_MODE 只能是 fixed 或 multiplier")

    sglang_server_text = scalars.get("SGLANG_SERVER_COMMAND", "sglang serve")
    sglang_benchmark_text = scalars.get("SGLANG_BENCHMARK_COMMAND", "")
    vllm_server_text = scalars.get("VLLM_SERVER_COMMAND", "vllm serve")
    vllm_benchmark_text = scalars.get(
        "VLLM_BENCHMARK_COMMAND", "vllm bench serve"
    )
    try:
        sglang_server_command = tuple(shlex.split(sglang_server_text))
        sglang_benchmark_command = tuple(shlex.split(sglang_benchmark_text))
        vllm_server_command = tuple(shlex.split(vllm_server_text))
        vllm_benchmark_command = tuple(shlex.split(vllm_benchmark_text))
    except ValueError as exc:
        raise ConfigError(f"框架命令解析失败: {exc}") from exc
    if not sglang_server_command:
        raise ConfigError("SGLANG_SERVER_COMMAND 不能为空")
    if not sglang_benchmark_command:
        sglang_benchmark_command = (
            sys.executable,
            "-m",
            "sglang.benchmark.serving",
        )
    if not vllm_server_command:
        raise ConfigError("VLLM_SERVER_COMMAND 不能为空")
    if not vllm_benchmark_command:
        raise ConfigError("VLLM_BENCHMARK_COMMAND 不能为空")

    extra_env_vars = tuple(sorted(arrays.get("ENV_VARS", {}).items()))
    for name, value in extra_env_vars:
        if not _ENV_NAME.fullmatch(name):
            raise ConfigError(f"ENV_VARS 包含无效环境变量名: {name!r}")
        if name in _RESERVED_ENV_NAMES:
            raise ConfigError(
                f"ENV_VARS 不能覆盖 {name}；请使用 GPU_BACKEND、"
                "GPU_VISIBLE_DEVICES 或 PYTORCH_ALLOC_CONF"
            )
        if "\x00" in value or "\x1f" in value:
            raise ConfigError(f"ENV_VARS[{name!r}] 包含不支持的控制字符")

    config = AppConfig(
        config_path=config_path,
        artifact_root=artifact_root.resolve(),
        models=tuple(models),
        framework=framework,
        gpu_backend=backend,
        gpu_visible_devices=scalars.get("GPU_VISIBLE_DEVICES", ""),
        gpu_memory_fraction=_as_float(
            scalars.get("GPU_MEMORY_FRACTION", "0.75"),
            "GPU_MEMORY_FRACTION",
        ),
        pytorch_alloc_conf=scalars.get(
            "PYTORCH_ALLOC_CONF", "expandable_segments:True"
        ),
        extra_env_vars=extra_env_vars,
        runtime_id=scalars.get("RUNTIME_ID", "").strip(),
        server_host=scalars.get("SERVER_HOST", "0.0.0.0").strip(),
        client_host=client_host,
        port=int(_as_int(scalars.get("PORT", "30003"), "PORT")),
        auto_find_port=_as_bool(
            scalars.get("AUTO_FIND_PORT", "false"), "AUTO_FIND_PORT"
        ),
        max_model_len=_as_int(
            scalars.get("MAX_MODEL_LEN", ""),
            "MAX_MODEL_LEN",
            allow_empty=True,
        ),
        startup_timeout_s=_as_float(
            scalars.get("STARTUP_TIMEOUT_S", "1800"), "STARTUP_TIMEOUT_S"
        ),
        health_check_interval_s=_as_float(
            scalars.get("HEALTH_CHECK_INTERVAL_S", "5"),
            "HEALTH_CHECK_INTERVAL_S",
        ),
        health_stable_count=int(
            _as_int(
                scalars.get("HEALTH_STABLE_COUNT", "3"),
                "HEALTH_STABLE_COUNT",
            )
        ),
        request_timeout_s=_as_float(
            scalars.get("REQUEST_TIMEOUT_S", "3600"), "REQUEST_TIMEOUT_S"
        ),
        stop_timeout_s=_as_float(
            scalars.get("STOP_TIMEOUT_S", "30"), "STOP_TIMEOUT_S"
        ),
        warmup_requests=int(
            _as_int(
                scalars.get("WARMUP_REQUESTS", "3"),
                "WARMUP_REQUESTS",
                minimum=0,
            )
        ),
        enable_speculative=_as_bool(
            scalars.get("ENABLE_SPECULATIVE", "false"), "ENABLE_SPECULATIVE"
        ),
        speculative_algorithm=scalars.get("SPECULATIVE_ALGORITHM", ""),
        speculative_num_steps=_as_int(
            scalars.get("SPECULATIVE_NUM_STEPS", ""),
            "SPECULATIVE_NUM_STEPS",
            allow_empty=True,
        ),
        speculative_eagle_topk=_as_int(
            scalars.get("SPECULATIVE_EAGLE_TOPK", ""),
            "SPECULATIVE_EAGLE_TOPK",
            allow_empty=True,
        ),
        speculative_num_draft_tokens=_as_int(
            scalars.get("SPECULATIVE_NUM_DRAFT_TOKENS", ""),
            "SPECULATIVE_NUM_DRAFT_TOKENS",
            allow_empty=True,
        ),
        enable_symm_mem=_as_bool(
            scalars.get("ENABLE_SYMM_MEM", "false"), "ENABLE_SYMM_MEM"
        ),
        disable_radix_cache=_as_bool(
            scalars.get("DISABLE_RADIX_CACHE", "false"),
            "DISABLE_RADIX_CACHE",
        ),
        cuda_graph_max_bs=_as_int(
            scalars.get("CUDA_GRAPH_MAX_BS", ""),
            "CUDA_GRAPH_MAX_BS",
            allow_empty=True,
        ),
        dtype=scalars.get("DTYPE", ""),
        quantization=scalars.get("QUANTIZATION", ""),
        trust_remote_code=_as_bool(
            scalars.get("TRUST_REMOTE_CODE", "false"), "TRUST_REMOTE_CODE"
        ),
        chat_template=scalars.get("CHAT_TEMPLATE", ""),
        benchmark_backend=(
            scalars.get("BENCHMARK_BACKEND", "").strip() or framework
        ),
        dataset_name=scalars.get("DATASET_NAME", "random-ids"),
        random_range_ratio=_as_float(
            scalars.get("RANDOM_RANGE_RATIO", "1"), "RANDOM_RANGE_RATIO"
        ),
        ignore_eos=_as_bool(scalars.get("IGNORE_EOS", "false"), "IGNORE_EOS"),
        seed=int(_as_int(scalars.get("SEED", "42"), "SEED", minimum=0)),
        stream_output=_as_bool(
            scalars.get("STREAM_OUTPUT", "true"), "STREAM_OUTPUT"
        ),
        test_io_pairs=tuple(io_pairs),
        request_rates=request_rates,
        max_concurrencies=concurrencies,
        num_prompts_mode=num_prompts_mode,
        num_prompts_fixed=int(
            _as_int(
                scalars.get("NUM_PROMPTS_FIXED", "100"), "NUM_PROMPTS_FIXED"
            )
        ),
        num_prompts_multiplier=int(
            _as_int(
                scalars.get("NUM_PROMPTS_MULTIPLIER", "5"),
                "NUM_PROMPTS_MULTIPLIER",
            )
        ),
        latency_early_stop=latency_early_stop,
        fail_fast=_as_bool(scalars.get("FAIL_FAST", "false"), "FAIL_FAST"),
        resume=_as_bool(scalars.get("RESUME", "false"), "RESUME"),
        sglang_server_command=sglang_server_command,
        sglang_benchmark_command=sglang_benchmark_command,
        vllm_server_command=vllm_server_command,
        vllm_benchmark_command=vllm_benchmark_command,
    )
    config.cases()
    model_keys = [model.key for model in config.models]
    if len(model_keys) != len(set(model_keys)):
        raise ConfigError("MODELS 中存在重复测试配置 key")
    filesystem_names = [safe_component(model.display_name) for model in config.models]
    if len(filesystem_names) != len(set(filesystem_names)):
        raise ConfigError(
            "多个测试配置显示名会映射到相同文件目录，请调整 MODEL_DISPLAY_NAMES"
        )
    if config.port > 65535:
        raise ConfigError("PORT 必须 <= 65535")
    if not 0 < config.gpu_memory_fraction <= 1:
        raise ConfigError("GPU_MEMORY_FRACTION 必须在 (0, 1] 范围内")
    if config.enable_speculative and not config.speculative_algorithm:
        raise ConfigError("ENABLE_SPECULATIVE=true 时必须配置 SPECULATIVE_ALGORITHM")
    return config


def select_models(config: AppConfig, requested: str | None) -> tuple[ModelConfig, ...]:
    if not requested:
        return config.models
    matches = tuple(
        model
        for model in config.models
        if requested in {model.key, model.display_name, model.served_model_name}
    )
    if not matches:
        available = ", ".join(model.display_name for model in config.models)
        raise ConfigError(f"未知模型 {requested!r}；可用模型: {available}")
    if len(matches) > 1:
        raise ConfigError(
            f"测试配置选择 {requested!r} 不唯一，请使用唯一的配置 key 或显示名"
        )
    return matches


def diff_compatibility(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> list[str]:
    differences: list[str] = []

    def walk(prefix: str, left: Any, right: Any) -> None:
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            for key in sorted(set(left) | set(right)):
                path = f"{prefix}.{key}" if prefix else str(key)
                if key not in left:
                    differences.append(f"{path}: 历史配置缺失，当前={right[key]!r}")
                elif key not in right:
                    differences.append(f"{path}: 历史={left[key]!r}，当前配置缺失")
                else:
                    walk(path, left[key], right[key])
        elif left != right:
            differences.append(f"{prefix}: 历史={left!r}，当前={right!r}")

    walk("", expected, actual)
    return differences
