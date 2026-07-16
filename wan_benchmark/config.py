"""Load and validate the independent Bash configuration for WAN I2V tests."""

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from utils.naming import safe_component


class WanConfigError(ValueError):
    """Raised when the WAN Bash configuration is invalid."""


@dataclass(frozen=True)
class WanDeploymentConfig:
    """One server deployment; keys remain unique even when model paths repeat."""

    key: str
    display_name: str
    model_dir: str
    model_path: str
    num_gpus: int
    sp_degree: int
    ulysses_degree: int
    ring_degree: int
    cfg_parallel: bool
    fsdp_inference: bool
    server_extra_args: tuple[str, ...]

    @property
    def parallel_mode(self) -> str:
        cfg = 2 if self.cfg_parallel else 1
        return (
            f"GPU{self.num_gpus}_SP{self.sp_degree}_"
            f"U{self.ulysses_degree}_R{self.ring_degree}_CFG{cfg}"
        )

    def compatibility_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "model_dir": self.model_dir,
            "model_path": self.model_path,
            "num_gpus": self.num_gpus,
            "sp_degree": self.sp_degree,
            "ulysses_degree": self.ulysses_degree,
            "ring_degree": self.ring_degree,
            "cfg_parallel": self.cfg_parallel,
            "fsdp_inference": self.fsdp_inference,
            "server_extra_args": list(self.server_extra_args),
        }


@dataclass(frozen=True, order=True)
class WanWorkload:
    """Video shape and sampling parameters shared by benchmark cases."""

    key: str
    width: int
    height: int
    num_frames: int
    num_inference_steps: int
    fps: int
    seed: int

    @property
    def size(self) -> str:
        """SGLang video API size value (width x height)."""
        return f"{self.width}x{self.height}"

    def compatibility_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "width": self.width,
            "height": self.height,
            "size": self.size,
            "num_frames": self.num_frames,
            "num_inference_steps": self.num_inference_steps,
            "fps": self.fps,
            "seed": self.seed,
        }


@dataclass(frozen=True, order=True)
class WanBenchmarkCase:
    """One workload/rate/concurrency combination for a deployment."""

    workload: WanWorkload
    request_rate: str
    max_concurrency: int
    num_prompts: int

    @property
    def workload_key(self) -> str:
        return self.workload.key

    @property
    def key(self) -> tuple[str, str, int, int]:
        return (
            self.workload.key,
            normalize_request_rate(self.request_rate),
            self.max_concurrency,
            self.num_prompts,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": self.workload.compatibility_dict(),
            "request_rate": self.request_rate,
            "max_concurrency": self.max_concurrency,
            "num_prompts": self.num_prompts,
        }


@dataclass(frozen=True)
class WanConfig:
    """Validated WAN deployment and benchmark matrix."""

    config_path: Path
    artifact_root: Path
    deployments: tuple[WanDeploymentConfig, ...]
    workloads: tuple[WanWorkload, ...]
    gpu_backend: str
    gpu_visible_devices: str
    pytorch_alloc_conf: str
    extra_env_vars: tuple[tuple[str, str], ...]
    server_host: str
    client_host: str
    port: int
    auto_find_port: bool
    startup_timeout_s: float
    health_check_interval_s: float
    health_stable_count: int
    ready_log_marker: str
    request_timeout_s: float
    poll_interval_s: float
    stop_timeout_s: float
    dataset_path: Path
    warmup_requests: int
    warmup_num_inference_steps: int
    request_rates: tuple[str, ...]
    max_concurrencies: tuple[int, ...]
    num_prompts: int
    fail_fast: bool
    resume: bool
    server_command: tuple[str, ...]

    @property
    def visible_device_ids(self) -> tuple[str, ...]:
        return tuple(
            item.strip()
            for item in self.gpu_visible_devices.split(",")
            if item.strip()
        )

    def cases(self) -> tuple[WanBenchmarkCase, ...]:
        cases = tuple(
            WanBenchmarkCase(
                workload=workload,
                request_rate=request_rate,
                max_concurrency=concurrency,
                num_prompts=self.num_prompts,
            )
            for workload in self.workloads
            for request_rate in self.request_rates
            for concurrency in self.max_concurrencies
        )
        keys = [case.key for case in cases]
        if len(keys) != len(set(keys)):
            raise WanConfigError("WAN 测试矩阵中存在重复组合")
        return cases

    def configured_environment(self) -> dict[str, str]:
        """Environment overrides shared by validation, server and client."""
        env = dict(self.extra_env_vars)
        if self.pytorch_alloc_conf:
            env["PYTORCH_ALLOC_CONF"] = self.pytorch_alloc_conf
        if self.gpu_backend == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = self.gpu_visible_devices
            if self.pytorch_alloc_conf:
                env["PYTORCH_CUDA_ALLOC_CONF"] = self.pytorch_alloc_conf
        else:
            env["HIP_VISIBLE_DEVICES"] = self.gpu_visible_devices
            env["ROCR_VISIBLE_DEVICES"] = self.gpu_visible_devices
            env["GPU_DEVICE_ORDINAL"] = self.gpu_visible_devices
            if self.pytorch_alloc_conf:
                env["PYTORCH_HIP_ALLOC_CONF"] = self.pytorch_alloc_conf
        return env

    def runtime_environment(self) -> dict[str, str]:
        env = dict(os.environ)
        for name in _RESERVED_ENV_NAMES:
            env.pop(name, None)
        env.update(self.configured_environment())
        return env

    def manifest_environment(self) -> dict[str, Any]:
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

    def compatibility_dict(
        self,
        deployment: WanDeploymentConfig,
        benchmark_case: WanBenchmarkCase | None = None,
    ) -> dict[str, Any]:
        benchmark_cases = (
            [benchmark_case.to_dict()]
            if benchmark_case is not None
            else [case.to_dict() for case in self.cases()]
        )
        return {
            "deployment": deployment.compatibility_dict(),
            "gpu_backend": self.gpu_backend,
            "gpu_visible_devices": self.gpu_visible_devices,
            "environment": self.manifest_environment(),
            "server_host": self.server_host,
            "client_host": self.client_host,
            "port": self.port,
            "auto_find_port": self.auto_find_port,
            "startup_timeout_s": self.startup_timeout_s,
            "health_check_interval_s": self.health_check_interval_s,
            "health_stable_count": self.health_stable_count,
            "ready_log_marker": self.ready_log_marker,
            "request_timeout_s": self.request_timeout_s,
            "poll_interval_s": self.poll_interval_s,
            "stop_timeout_s": self.stop_timeout_s,
            "dataset_path": str(self.dataset_path),
            "warmup_requests": self.warmup_requests,
            "warmup_num_inference_steps": self.warmup_num_inference_steps,
            "fail_fast": self.fail_fast,
            "cases": benchmark_cases,
            "server_command": list(self.server_command),
        }

    def compatibility_hash(
        self,
        deployment: WanDeploymentConfig,
        benchmark_case: WanBenchmarkCase | None = None,
    ) -> str:
        payload = json.dumps(
            self.compatibility_dict(deployment, benchmark_case),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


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


def normalize_request_rate(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"inf", "infinity", "+inf", "+infinity"}:
        return "inf"
    try:
        parsed = float(normalized)
    except ValueError as exc:
        raise WanConfigError(f"无效 request rate: {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise WanConfigError(f"request rate 必须为正数或 inf: {value!r}")
    return format(parsed, "g")


def _as_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise WanConfigError(f"{name} 必须为 true/false，当前为 {value!r}")


def _as_int(value: str, name: str, *, minimum: int = 1) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise WanConfigError(f"{name} 必须为整数，当前为 {value!r}") from exc
    if parsed < minimum:
        raise WanConfigError(f"{name} 必须 >= {minimum}，当前为 {parsed}")
    return parsed


def _as_float(value: str, name: str, *, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise WanConfigError(f"{name} 必须为数字，当前为 {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= minimum:
        raise WanConfigError(f"{name} 必须 > {minimum}，当前为 {value!r}")
    return parsed


def _ordered_array(values: Mapping[str, str]) -> list[str]:
    def sort_key(item: tuple[str, str]) -> tuple[int, str]:
        index = item[0]
        return (int(index), "") if index.isdigit() else (sys.maxsize, index)

    return [value for _, value in sorted(values.items(), key=sort_key)]


def _array_value(
    arrays: Mapping[str, Mapping[str, str]],
    array_name: str,
    key: str,
    default: str = "",
) -> str:
    return arrays.get(array_name, {}).get(key, default)


def _parse_dump(data: bytes) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    scalars: dict[str, str] = {}
    arrays: dict[str, dict[str, str]] = {}
    for raw_record in data.split(b"\0"):
        if not raw_record:
            continue
        try:
            kind, name, key, value = raw_record.decode("utf-8").split("\x1f", 3)
        except (UnicodeDecodeError, ValueError) as exc:
            raise WanConfigError("WAN config.sh 导出数据格式无效") from exc
        if kind == "S":
            scalars[name] = value
        elif kind == "A":
            arrays.setdefault(name, {})[key] = value
        else:
            raise WanConfigError(f"未知 WAN 配置记录类型: {kind!r}")
    return scalars, arrays


def _bash_executable() -> str | None:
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


def _load_raw(
    config_path: Path,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    bash = _bash_executable()
    if bash is None:
        raise WanConfigError("未找到可用 bash；WAN config.sh 需要 Bash 4.3 或更高版本")
    loader = Path(__file__).with_name("config_dump.sh")
    try:
        completed = subprocess.run(
            [bash, str(loader), str(config_path)],
            check=False,
            capture_output=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise WanConfigError("未找到 bash；无法读取 WAN config.sh") from exc
    except subprocess.TimeoutExpired as exc:
        raise WanConfigError("读取 WAN config.sh 超时") from exc
    if completed.returncode != 0:
        error = completed.stderr.decode("utf-8", errors="replace").strip()
        raise WanConfigError(f"读取 WAN config.sh 失败: {error}")
    return _parse_dump(completed.stdout)


def _relative_path(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def load_wan_config(path: str | Path) -> WanConfig:
    """Source a WAN Bash config, convert it to typed values and validate it."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise WanConfigError(f"WAN 配置文件不存在: {config_path}")
    scalars, arrays = _load_raw(config_path)

    deployment_keys = _ordered_array(arrays.get("WAN_CASES", {}))
    if not deployment_keys:
        raise WanConfigError("WAN_CASES 不能为空")
    deployments: list[WanDeploymentConfig] = []
    for key in deployment_keys:
        model_dir = _array_value(arrays, "WAN_CASE_MODEL_DIRS", key)
        model_path = _array_value(arrays, "WAN_CASE_MODEL_PATHS", key)
        if not model_dir or not model_path:
            raise WanConfigError(f"WAN 部署 {key!r} 缺少模型目录或模型路径")
        extra_text = _array_value(arrays, "WAN_CASE_SERVER_EXTRA_ARGS", key)
        try:
            extra_args = tuple(shlex.split(extra_text))
        except ValueError as exc:
            raise WanConfigError(
                f"WAN 部署 {key!r} 的 SERVER_EXTRA_ARGS 无法解析: {exc}"
            ) from exc
        deployment = WanDeploymentConfig(
            key=key,
            display_name=_array_value(
                arrays, "WAN_CASE_DISPLAY_NAMES", key, key
            ),
            model_dir=model_dir,
            model_path=model_path,
            num_gpus=_as_int(
                _array_value(arrays, "WAN_CASE_NUM_GPUS", key, "1"),
                f"{key}.NUM_GPUS",
            ),
            sp_degree=_as_int(
                _array_value(arrays, "WAN_CASE_SP_DEGREES", key, "1"),
                f"{key}.SP_DEGREE",
            ),
            ulysses_degree=_as_int(
                _array_value(arrays, "WAN_CASE_ULYSSES_DEGREES", key, "1"),
                f"{key}.ULYSSES_DEGREE",
            ),
            ring_degree=_as_int(
                _array_value(arrays, "WAN_CASE_RING_DEGREES", key, "1"),
                f"{key}.RING_DEGREE",
            ),
            cfg_parallel=_as_bool(
                _array_value(arrays, "WAN_CASE_CFG_PARALLEL", key, "false"),
                f"{key}.CFG_PARALLEL",
            ),
            fsdp_inference=_as_bool(
                _array_value(arrays, "WAN_CASE_FSDP_INFERENCE", key, "false"),
                f"{key}.FSDP_INFERENCE",
            ),
            server_extra_args=extra_args,
        )
        if not deployment.display_name.strip():
            raise WanConfigError(f"WAN 部署 {key!r} 的 DISPLAY_NAME 不能为空")
        if deployment.sp_degree != (
            deployment.ulysses_degree * deployment.ring_degree
        ):
            raise WanConfigError(
                f"WAN 部署 {key!r}: SP_DEGREE 必须等于 "
                "ULYSSES_DEGREE × RING_DEGREE"
            )
        if deployment.num_gpus % deployment.sp_degree:
            raise WanConfigError(
                f"WAN 部署 {key!r}: NUM_GPUS 必须能被 SP_DEGREE 整除"
            )
        cfg_degree = deployment.num_gpus // deployment.sp_degree
        expected_cfg_degree = 2 if deployment.cfg_parallel else 1
        if cfg_degree != expected_cfg_degree:
            raise WanConfigError(
                f"WAN 部署 {key!r}: 当前 NUM_GPUS/SP_DEGREE={cfg_degree}，"
                f"CFG_PARALLEL={str(deployment.cfg_parallel).lower()} 要求该值为 "
                f"{expected_cfg_degree}"
            )
        deployments.append(deployment)

    workload_keys = _ordered_array(arrays.get("WAN_WORKLOADS", {}))
    if not workload_keys:
        raise WanConfigError("WAN_WORKLOADS 不能为空")
    workloads = tuple(
        WanWorkload(
            key=key,
            width=_as_int(
                _array_value(arrays, "WAN_WORKLOAD_WIDTHS", key),
                f"{key}.WIDTH",
            ),
            height=_as_int(
                _array_value(arrays, "WAN_WORKLOAD_HEIGHTS", key),
                f"{key}.HEIGHT",
            ),
            num_frames=_as_int(
                _array_value(arrays, "WAN_WORKLOAD_NUM_FRAMES", key),
                f"{key}.NUM_FRAMES",
            ),
            num_inference_steps=_as_int(
                _array_value(
                    arrays, "WAN_WORKLOAD_NUM_INFERENCE_STEPS", key
                ),
                f"{key}.NUM_INFERENCE_STEPS",
            ),
            fps=_as_int(
                _array_value(arrays, "WAN_WORKLOAD_FPS", key),
                f"{key}.FPS",
            ),
            seed=_as_int(
                _array_value(arrays, "WAN_WORKLOAD_SEEDS", key),
                f"{key}.SEED",
                minimum=0,
            ),
        )
        for key in workload_keys
    )

    backend = scalars.get("GPU_BACKEND", "cuda").strip().lower()
    if backend not in {"cuda", "rocm"}:
        raise WanConfigError(
            f"GPU_BACKEND 只能为 cuda 或 rocm，当前为 {backend!r}"
        )
    visible_devices = scalars.get("GPU_VISIBLE_DEVICES", "").strip()
    visible_ids = tuple(
        item.strip() for item in visible_devices.split(",") if item.strip()
    )
    if not visible_ids:
        raise WanConfigError("GPU_VISIBLE_DEVICES 不能为空")
    if len(visible_ids) != len(set(visible_ids)):
        raise WanConfigError("GPU_VISIBLE_DEVICES 不能包含重复设备")
    for deployment in deployments:
        if deployment.num_gpus > len(visible_ids):
            raise WanConfigError(
                f"WAN 部署 {deployment.key!r} 需要 {deployment.num_gpus} 张卡，"
                f"GPU_VISIBLE_DEVICES 只配置了 {len(visible_ids)} 张"
            )

    request_rates = tuple(
        normalize_request_rate(value)
        for value in _ordered_array(arrays.get("REQUEST_RATES", {}))
    )
    if not request_rates:
        raise WanConfigError("REQUEST_RATES 不能为空")
    max_concurrencies = tuple(
        _as_int(value, "MAX_CONCURRENCIES")
        for value in _ordered_array(arrays.get("MAX_CONCURRENCIES", {}))
    )
    if not max_concurrencies:
        raise WanConfigError("MAX_CONCURRENCIES 不能为空")

    extra_env_vars = tuple(sorted(arrays.get("ENV_VARS", {}).items()))
    for name, value in extra_env_vars:
        if not _ENV_NAME.fullmatch(name):
            raise WanConfigError(f"ENV_VARS 包含无效变量名: {name!r}")
        if name in _RESERVED_ENV_NAMES:
            raise WanConfigError(
                f"ENV_VARS 不能覆盖 {name}；请使用统一 GPU/allocator 配置"
            )
        if "\0" in value or "\x1f" in value:
            raise WanConfigError(
                f"ENV_VARS[{name!r}] 包含不支持的控制字符"
            )

    server_host = scalars.get("SERVER_HOST", "0.0.0.0").strip()
    client_host = scalars.get("CLIENT_HOST", "127.0.0.1").strip()
    if not server_host:
        raise WanConfigError("SERVER_HOST 不能为空")
    if not client_host:
        raise WanConfigError("CLIENT_HOST 不能为空")
    if client_host in {"0.0.0.0", "::"}:
        raise WanConfigError("CLIENT_HOST 不能使用通配监听地址 0.0.0.0 或 ::")
    port = _as_int(scalars.get("PORT", "30000"), "PORT")
    if port > 65535:
        raise WanConfigError("PORT 必须 <= 65535")
    ready_marker = scalars.get(
        "READY_LOG_MARKER", "The server is fired up and ready to roll!"
    )
    if not ready_marker.strip():
        raise WanConfigError("READY_LOG_MARKER 不能为空")
    try:
        server_command = tuple(
            shlex.split(scalars.get("WAN_SERVER_COMMAND", "sglang serve"))
        )
    except ValueError as exc:
        raise WanConfigError(f"WAN_SERVER_COMMAND 无法解析: {exc}") from exc
    if not server_command:
        raise WanConfigError("WAN_SERVER_COMMAND 不能为空")

    dataset_value = scalars.get("DATASET_PATH", "/data/i2v_images").strip()
    if not dataset_value:
        raise WanConfigError("DATASET_PATH 不能为空")

    config = WanConfig(
        config_path=config_path,
        artifact_root=_relative_path(
            scalars.get("ARTIFACT_ROOT", ".") or ".", config_path
        ),
        deployments=tuple(deployments),
        workloads=workloads,
        gpu_backend=backend,
        gpu_visible_devices=",".join(visible_ids),
        pytorch_alloc_conf=scalars.get(
            "PYTORCH_ALLOC_CONF", "expandable_segments:True"
        ),
        extra_env_vars=extra_env_vars,
        server_host=server_host,
        client_host=client_host,
        port=port,
        auto_find_port=_as_bool(
            scalars.get("AUTO_FIND_PORT", "true"), "AUTO_FIND_PORT"
        ),
        startup_timeout_s=_as_float(
            scalars.get("STARTUP_TIMEOUT_S", "3600"), "STARTUP_TIMEOUT_S"
        ),
        health_check_interval_s=_as_float(
            scalars.get("HEALTH_CHECK_INTERVAL_S", "5"),
            "HEALTH_CHECK_INTERVAL_S",
        ),
        health_stable_count=_as_int(
            scalars.get("HEALTH_STABLE_COUNT", "3"), "HEALTH_STABLE_COUNT"
        ),
        ready_log_marker=ready_marker,
        request_timeout_s=_as_float(
            scalars.get("REQUEST_TIMEOUT_S", "7200"), "REQUEST_TIMEOUT_S"
        ),
        poll_interval_s=_as_float(
            scalars.get("POLL_INTERVAL_S", "2"), "POLL_INTERVAL_S"
        ),
        stop_timeout_s=_as_float(
            scalars.get("STOP_TIMEOUT_S", "30"), "STOP_TIMEOUT_S"
        ),
        dataset_path=_relative_path(dataset_value, config_path),
        warmup_requests=_as_int(
            scalars.get("WARMUP_REQUESTS", "1"),
            "WARMUP_REQUESTS",
            minimum=0,
        ),
        warmup_num_inference_steps=_as_int(
            scalars.get("WARMUP_NUM_INFERENCE_STEPS", "1"),
            "WARMUP_NUM_INFERENCE_STEPS",
        ),
        request_rates=request_rates,
        max_concurrencies=max_concurrencies,
        num_prompts=_as_int(scalars.get("NUM_PROMPTS", "4"), "NUM_PROMPTS"),
        fail_fast=_as_bool(scalars.get("FAIL_FAST", "false"), "FAIL_FAST"),
        resume=_as_bool(scalars.get("RESUME", "false"), "RESUME"),
        server_command=server_command,
    )
    config.cases()
    deployment_keys_seen = [deployment.key for deployment in config.deployments]
    if len(deployment_keys_seen) != len(set(deployment_keys_seen)):
        raise WanConfigError("WAN_CASES 包含重复 CASE_KEY")
    workload_keys_seen = [workload.key for workload in config.workloads]
    if len(workload_keys_seen) != len(set(workload_keys_seen)):
        raise WanConfigError("WAN_WORKLOADS 包含重复 WORKLOAD_KEY")
    filesystem_names = [
        safe_component(deployment.key) for deployment in config.deployments
    ]
    if len(filesystem_names) != len(set(filesystem_names)):
        raise WanConfigError(
            "多个 WAN CASE_KEY 会映射到相同产物目录，请调整 CASE_KEY"
        )
    workload_filesystem_names = [
        safe_component(workload.key) for workload in config.workloads
    ]
    if len(workload_filesystem_names) != len(set(workload_filesystem_names)):
        raise WanConfigError(
            "多个 WAN WORKLOAD_KEY 会映射到相同文件名，请使用不同名称"
        )
    return config


def select_deployments(
    config: WanConfig, requested: str | None
) -> tuple[WanDeploymentConfig, ...]:
    """Select one deployment by unique key/display name, or all when omitted."""
    if not requested:
        return config.deployments
    matches = tuple(
        deployment
        for deployment in config.deployments
        if requested in {deployment.key, deployment.display_name}
    )
    if not matches:
        available = ", ".join(item.key for item in config.deployments)
        raise WanConfigError(
            f"未知 WAN 部署 {requested!r}；可用 CASE_KEY: {available}"
        )
    if len(matches) > 1:
        raise WanConfigError(
            f"WAN 部署选择 {requested!r} 不唯一，请使用唯一 CASE_KEY"
        )
    return matches
