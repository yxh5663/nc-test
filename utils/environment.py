"""Runtime validation and environment manifest collection."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from utils.config import AppConfig, ModelConfig


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str


def _command_exists(command: Sequence[str]) -> bool:
    if not command:
        return False
    executable = command[0]
    if Path(executable).is_file():
        return True
    return shutil.which(executable) is not None


def is_port_available(host: str, port: int) -> bool:
    bind_host = host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((bind_host, port))
    except OSError:
        return False
    return True


def find_available_port(host: str) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def validate_static(config: AppConfig, model: ModelConfig) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if config.client_host in {"0.0.0.0", "::"}:
        issues.append(
            ValidationIssue("error", "client_host", "CLIENT_HOST 不能是通配监听地址")
        )
    if any(value < 1 for value in (model.tp, model.pp, model.dp, model.ep)):
        issues.append(
            ValidationIssue("error", "parallel", "TP/PP/DP/EP 必须都是正整数")
        )
    visible = len(config.visible_device_ids)
    if config.gpu_backend != "cpu":
        if not config.visible_device_ids:
            issues.append(
                ValidationIssue("error", "gpu_visible", "GPU_VISIBLE_DEVICES 不能为空")
            )
        if len(config.visible_device_ids) != len(set(config.visible_device_ids)):
            issues.append(
                ValidationIssue("error", "gpu_visible", "GPU_VISIBLE_DEVICES 中存在重复设备")
            )
        minimum_visible = (
            model.tp * model.pp * model.dp
            if config.framework == "vllm"
            else max(model.tp, model.pp, model.dp, model.ep)
        )
        if visible < minimum_visible:
            issues.append(
                ValidationIssue(
                    "error",
                    "gpu_count",
                    f"可见 GPU 数 {visible} 小于并行维度下界 {minimum_visible}",
                )
            )
        if config.framework == "sglang" and (model.dp != 1 or model.pp != 1):
            issues.append(
                ValidationIssue(
                    "warning",
                    "topology",
                    "SGLang 的 DP/PP GPU 拓扑随版本和模式变化；已校验各维度下界，"
                    "启动时仍以当前 CLI/worker 的实际拓扑校验为准",
                )
            )
        if config.framework == "sglang" and model.ep > 1 and not any(
            arg in {"--ep-size", "--expert-parallel-size", "--enable-ep-moe"}
            for arg in model.extra_args
        ):
            issues.append(
                ValidationIssue(
                    "warning",
                    "expert_parallel",
                    "EP > 1；适配器会传递 EP size，请确认模型为 MoE 且当前 SGLang 版本支持该模式",
                )
            )
        if config.framework == "vllm" and model.ep > 1:
            expected_ep = model.tp * model.dp
            if model.ep != expected_ep:
                issues.append(
                    ValidationIssue(
                        "error",
                        "expert_parallel",
                        f"vLLM 的 EP 不单独接收 size；启用后按 TP*DP={expected_ep} "
                        f"切分专家，因此 MODEL_EP 应配置为 {expected_ep} 或 1，"
                        f"当前为 {model.ep}",
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "expert_parallel",
                        "vLLM expert parallel 已启用，请确认当前模型为 MoE",
                    )
                )
    return issues


def validate_runtime(
    config: AppConfig,
    model: ModelConfig,
    *,
    check_port: bool = True,
) -> list[ValidationIssue]:
    issues = validate_static(config, model)
    if not Path(model.model_path).exists():
        issues.append(
            ValidationIssue("error", "model_path", f"模型路径不存在: {model.model_path}")
        )
    if not Path(model.tokenizer_path).exists():
        issues.append(
            ValidationIssue(
                "error", "tokenizer_path", f"tokenizer 路径不存在: {model.tokenizer_path}"
            )
        )
    if not _command_exists(config.server_command):
        issues.append(
            ValidationIssue(
                "error",
                "server_command",
                f"找不到服务命令: {config.server_command[0]}",
            )
        )
    if not _command_exists(config.benchmark_command):
        issues.append(
            ValidationIssue(
                "error",
                "benchmark_command",
                f"找不到 benchmark 命令: {config.benchmark_command[0]}",
            )
        )
    benchmark_command = config.benchmark_command
    benchmark_module = (
        benchmark_command[2]
        if (
            len(benchmark_command) >= 3
            and Path(benchmark_command[0]).resolve() == Path(sys.executable).resolve()
            and benchmark_command[1] == "-m"
            and benchmark_command[2]
            in {"sglang.benchmark.serving", "sglang.bench_serving"}
        )
        else None
    )
    if benchmark_module is not None:
        try:
            benchmark_spec = importlib.util.find_spec(benchmark_module)
        except ModuleNotFoundError:
            benchmark_spec = None
        if benchmark_spec is None:
            issues.append(
                ValidationIssue(
                    "error", "sglang_benchmark", f"无法导入 {benchmark_module}"
                )
            )
    if config.gpu_backend == "cuda":
        if shutil.which("nvidia-smi") is None:
            issues.append(
                ValidationIssue("error", "cuda", "未找到 nvidia-smi，无法确认 CUDA GPU")
            )
        else:
            detected_text = _run_text(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]
            )
            detected_ids = {
                line.strip() for line in detected_text.splitlines() if line.strip()
            }
            if not detected_ids:
                issues.append(
                    ValidationIssue("error", "cuda", "nvidia-smi 未返回可用 CUDA GPU")
                )
            else:
                numeric_requested = {
                    item for item in config.visible_device_ids if item.isdigit()
                }
                missing = sorted(numeric_requested - detected_ids)
                if missing:
                    issues.append(
                        ValidationIssue(
                            "error",
                            "gpu_visible",
                            "GPU_VISIBLE_DEVICES 包含不存在的物理索引: "
                            + ", ".join(missing),
                        )
                    )
                if len(config.visible_device_ids) > len(detected_ids):
                    issues.append(
                        ValidationIssue(
                            "error",
                            "gpu_count",
                            f"配置了 {len(config.visible_device_ids)} 个可见设备，"
                            f"但 nvidia-smi 只检测到 {len(detected_ids)} 个 GPU",
                        )
                    )
    if config.gpu_backend == "rocm":
        smi_command = next(
            (
                name
                for name in ("hy-smi", "rocm-smi", "amd-smi")
                if shutil.which(name)
            ),
            None,
        )
        if smi_command is None:
            issues.append(
                ValidationIssue(
                    "error",
                    "rocm",
                    "未找到海光/ROCm 管理工具 hy-smi、rocm-smi 或 amd-smi",
                )
            )
    if check_port and not is_port_available(config.server_host, config.port):
        severity = "warning" if config.auto_find_port else "error"
        issues.append(
            ValidationIssue(
                severity,
                "port",
                f"端口 {config.port} 已被占用"
                + ("，将自动选择空闲端口" if config.auto_find_port else ""),
            )
        )
    try:
        config.artifact_root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=config.artifact_root, delete=True):
            pass
    except OSError as exc:
        issues.append(
            ValidationIssue(
                "error", "output_permissions", f"输出目录不可写: {config.artifact_root}: {exc}"
            )
        )
    return issues


def _run_text(command: Sequence[str], timeout: float = 10) -> str:
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (completed.stdout or completed.stderr).strip()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _cpu_info() -> str:
    if Path("/proc/cpuinfo").is_file():
        try:
            for line in Path("/proc/cpuinfo").read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[-1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _memory_info() -> str:
    if Path("/proc/meminfo").is_file():
        try:
            for line in Path("/proc/meminfo").read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.startswith("MemTotal:"):
                    return line.split(":", 1)[-1].strip()
        except OSError:
            pass
    return "unknown"


def collect_environment(config: AppConfig) -> dict[str, Any]:
    gpu_models: list[str] = []
    driver = ""
    accelerator_version = ""
    if config.gpu_backend == "cuda":
        output = _run_text(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ]
        )
        for line in output.splitlines():
            parts = [part.strip() for part in line.split(",", 1)]
            if parts and parts[0]:
                gpu_models.append(parts[0])
            if len(parts) > 1:
                driver = parts[1]
        accelerator_version = _run_text(["nvcc", "--version"])
    elif config.gpu_backend == "rocm":
        smi_command = next(
            (
                name
                for name in ("hy-smi", "rocm-smi", "amd-smi")
                if shutil.which(name)
            ),
            "rocm-smi",
        )
        smi_args = [smi_command]
        if smi_command == "rocm-smi":
            smi_args.append("--showproductname")
        output = _run_text(smi_args)
        gpu_models = [line.strip() for line in output.splitlines() if line.strip()]
        accelerator_version = _run_text(["hipcc", "--version"]) or _run_text(
            ["hipconfig", "--version"]
        )

    torch_version = package_version("torch")
    return {
        "hostname": socket.gethostname(),
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "framework_version": package_version(config.framework),
        "pytorch_version": torch_version,
        "gpu_backend": config.gpu_backend,
        "accelerator_version": accelerator_version,
        "gpu_driver_version": driver,
        "gpu_models": gpu_models,
        "gpu_count_detected": len(gpu_models),
        "gpu_visible_devices": config.gpu_visible_devices,
        "configured_environment": config.manifest_environment(),
        "cpu": _cpu_info(),
        "memory": _memory_info(),
    }
