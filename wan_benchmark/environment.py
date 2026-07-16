"""Runtime validation and environment metadata for WAN benchmarks."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from utils.environment import ValidationIssue, package_version


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def _command_exists(command: Sequence[str]) -> bool:
    if not command:
        return False
    executable = command[0]
    if os.path.isabs(executable) or os.sep in executable:
        return Path(executable).is_file()
    return shutil.which(executable) is not None


def _run_text(
    command: Sequence[str],
    timeout_s: float = 10,
    *,
    env: dict[str, str] | None = None,
) -> str:
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=timeout_s,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (completed.stdout or completed.stderr or "").strip()


_VISIBLE_DEVICE_COUNT_CACHE: dict[tuple[str, str, str], int | None] = {}


def _visible_device_count(config: Any) -> int | None:
    """Ask the target PyTorch runtime how many configured devices are usable."""

    cache_key = (sys.executable, config.gpu_backend, config.gpu_visible_devices)
    if cache_key in _VISIBLE_DEVICE_COUNT_CACHE:
        return _VISIBLE_DEVICE_COUNT_CACHE[cache_key]
    output = _run_text(
        [
            sys.executable,
            "-c",
            "import torch; print(int(torch.cuda.device_count()))",
        ],
        timeout_s=30,
        env=config.runtime_environment(),
    )
    try:
        count = int(output.splitlines()[-1].strip())
    except (IndexError, ValueError):
        count = None
    _VISIBLE_DEVICE_COUNT_CACHE[cache_key] = count
    return count


def discover_images(dataset_path: Path) -> tuple[Path, ...]:
    if not dataset_path.is_dir():
        return ()
    return tuple(
        sorted(
            (
                path.resolve()
                for path in dataset_path.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda path: (path.name.casefold(), str(path)),
        )
    )


def validate_wan_static(config: Any, deployment: Any) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if len(config.visible_device_ids) < deployment.num_gpus:
        issues.append(
            ValidationIssue(
                "error",
                "gpu_count",
                f"部署 {deployment.display_name} 需要 {deployment.num_gpus} 个设备，"
                f"GPU_VISIBLE_DEVICES 只有 {len(config.visible_device_ids)} 个",
            )
        )
    if deployment.sp_degree != deployment.ulysses_degree * deployment.ring_degree:
        issues.append(
            ValidationIssue(
                "error",
                "parallelism",
                "SP_DEGREE 必须等于 ULYSSES_DEGREE × RING_DEGREE",
            )
        )
    if deployment.num_gpus % deployment.sp_degree != 0:
        issues.append(
            ValidationIssue(
                "error",
                "parallelism",
                "NUM_GPUS 必须能被 SP_DEGREE 整除",
            )
        )
    if deployment.cfg_parallel and deployment.num_gpus < 2:
        issues.append(
            ValidationIssue(
                "error", "cfg_parallel", "CFG parallel 至少需要两个设备"
            )
        )
    if not config.dataset_path.is_dir():
        issues.append(
            ValidationIssue(
                "error", "dataset_path", f"I2V 数据目录不存在: {config.dataset_path}"
            )
        )
    elif not discover_images(config.dataset_path):
        issues.append(
            ValidationIssue(
                "error",
                "dataset_images",
                f"I2V 数据目录没有 JPG/JPEG/PNG/WEBP: {config.dataset_path}",
            )
        )
    return issues


def validate_wan_runtime(
    config: Any,
    deployment: Any,
    *,
    check_port: bool = True,
) -> list[ValidationIssue]:
    from utils.environment import is_port_available

    issues = validate_wan_static(config, deployment)
    if not Path(deployment.model_path).exists():
        issues.append(
            ValidationIssue(
                "error", "model_path", f"WAN 模型路径不存在: {deployment.model_path}"
            )
        )
    if not _command_exists(config.server_command):
        issues.append(
            ValidationIssue(
                "error",
                "server_command",
                f"找不到 WAN 服务命令: {config.server_command[0] if config.server_command else ''}",
            )
        )
    if importlib.util.find_spec("aiohttp") is None:
        issues.append(
            ValidationIssue("error", "aiohttp", "项目异步 WAN 客户端需要 aiohttp")
        )
    if config.gpu_backend == "cuda":
        if shutil.which("nvidia-smi") is None:
            issues.append(
                ValidationIssue("error", "cuda", "找不到 nvidia-smi，无法确认 CUDA GPU")
            )
        else:
            detected = {
                line.strip()
                for line in _run_text(
                    ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]
                ).splitlines()
                if line.strip()
            }
            requested = {item for item in config.visible_device_ids if item.isdigit()}
            missing = sorted(requested - detected)
            if missing:
                issues.append(
                    ValidationIssue(
                        "error",
                        "gpu_visible",
                        "GPU_VISIBLE_DEVICES 包含不存在的物理索引: "
                        + ", ".join(missing),
                    )
                )
    elif config.gpu_backend == "rocm":
        if not any(shutil.which(name) for name in ("hy-smi", "rocm-smi", "amd-smi")):
            issues.append(
                ValidationIssue(
                    "error",
                    "rocm",
                    "找不到 hy-smi、rocm-smi 或 amd-smi，无法确认 ROCm/DCU",
                )
            )
    visible_count = _visible_device_count(config)
    if visible_count is None:
        issues.append(
            ValidationIssue(
                "error",
                "pytorch_gpu_probe",
                "无法通过当前 PyTorch 运行时确认可见 GPU/DCU 数量",
            )
        )
    elif visible_count < deployment.num_gpus:
        issues.append(
            ValidationIssue(
                "error",
                "pytorch_gpu_count",
                f"PyTorch 仅发现 {visible_count} 个可见设备，"
                f"部署需要 {deployment.num_gpus} 个",
            )
        )
    if check_port and not is_port_available(config.server_host, config.port):
        issues.append(
            ValidationIssue(
                "warning" if config.auto_find_port else "error",
                "port",
                f"端口 {config.port} 已被占用"
                + ("，运行时将自动选择空闲端口" if config.auto_find_port else ""),
            )
        )
    try:
        config.artifact_root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=config.artifact_root, delete=True):
            pass
    except OSError as exc:
        issues.append(
            ValidationIssue(
                "error",
                "output_permissions",
                f"WAN 产物目录不可写: {config.artifact_root}: {exc}",
            )
        )
    return issues


def collect_wan_environment(config: Any) -> dict[str, Any]:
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
        smi = next(
            (name for name in ("hy-smi", "rocm-smi", "amd-smi") if shutil.which(name)),
            "rocm-smi",
        )
        output = _run_text([smi, "--showproductname"] if smi == "rocm-smi" else [smi])
        gpu_models = [line.strip() for line in output.splitlines() if line.strip()]
        accelerator_version = _run_text(["hipcc", "--version"]) or _run_text(
            ["hipconfig", "--version"]
        )
    configured_environment = (
        config.manifest_environment()
        if hasattr(config, "manifest_environment")
        else config.configured_environment()
    )
    return {
        "hostname": socket.gethostname(),
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "sglang_version": package_version("sglang"),
        "diffusers_version": package_version("diffusers"),
        "pytorch_version": package_version("torch"),
        "aiohttp_version": package_version("aiohttp"),
        "gpu_backend": config.gpu_backend,
        "accelerator_version": accelerator_version,
        "gpu_driver_version": driver,
        "gpu_models": gpu_models,
        "gpu_count_detected": len(gpu_models),
        "gpu_visible_devices": config.gpu_visible_devices,
        "configured_environment": configured_environment,
    }
