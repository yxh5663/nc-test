"""End-to-end WAN image-to-video benchmark orchestration."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import shutil
import signal
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from adapters.base import CapabilityError, command_text
from utils.environment import ValidationIssue, find_available_port, is_port_available
from utils.logging import configure_logging
from utils.naming import iso_now, local_timestamp, make_run_id, safe_component
from utils.process import ProcessManager
from utils.status import RunStatus, StatusStore, atomic_write_json, read_json
from wan_benchmark.artifacts import WanArtifactPaths
from wan_benchmark.client import (
    WanBenchmarkResult,
    WanClientConfig,
    WanVideoRequest,
    run_benchmark,
)
from wan_benchmark.config import (
    WanBenchmarkCase,
    WanConfig,
    WanConfigError,
    WanDeploymentConfig,
    load_wan_config,
    normalize_request_rate,
    select_deployments,
)
from wan_benchmark.environment import (
    collect_wan_environment,
    discover_images,
    validate_wan_runtime,
    validate_wan_static,
)
from wan_benchmark.result_writer import WanResultWriter
from wan_benchmark.server import (
    WanRunCancelled,
    WanServerAdapter,
    WanServerStartupError,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class WanDeploymentRunResult:
    deployment: str
    final_status: str
    csv_path: Path
    completed_cases: int
    failed_cases: int

    @property
    def successful(self) -> bool:
        return self.final_status == "completed"


def _issues_have_errors(issues: Iterable[ValidationIssue]) -> bool:
    return any(issue.severity == "error" for issue in issues)


def _log_issues(issues: Iterable[ValidationIssue]) -> None:
    for issue in issues:
        log = LOGGER.error if issue.severity == "error" else LOGGER.warning
        log("[%s] %s", issue.code, issue.message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_metadata(images: Sequence[Path]) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path),
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "prompt": path.stem,
        }
        for path in images
    ]


def _case_id(deployment: WanDeploymentConfig, case: WanBenchmarkCase) -> str:
    rate = normalize_request_rate(case.request_rate)
    return (
        f"{deployment.key}|{case.workload.key}|R{rate}|"
        f"C{case.max_concurrency}|N{case.num_prompts}"
    )


def _case_stem(
    deployment: WanDeploymentConfig,
    case: WanBenchmarkCase,
    timestamp: str,
) -> str:
    rate = safe_component(normalize_request_rate(case.request_rate), fallback="inf")
    return (
        f"{safe_component(deployment.display_name)}_{deployment.parallel_mode}_"
        f"{safe_component(case.workload.key)}_R{rate}_C{case.max_concurrency}_"
        f"N{case.num_prompts}_{timestamp}"
    )


def _compatibility_payload(
    config: WanConfig,
    deployment: WanDeploymentConfig,
    inputs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    payload = config.compatibility_dict(deployment)
    payload["dataset_inputs"] = [dict(item) for item in inputs]
    return payload


def _compatibility_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _compatibility_differences(
    expected: Any,
    actual: Any,
    prefix: str = "",
) -> list[str]:
    differences: list[str] = []
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        for key in sorted(set(expected) | set(actual)):
            child = f"{prefix}.{key}" if prefix else str(key)
            if key not in expected:
                differences.append(f"{child}: 历史配置缺少，当前={actual[key]!r}")
            elif key not in actual:
                differences.append(f"{child}: 历史={expected[key]!r}，当前缺少")
            else:
                differences.extend(
                    _compatibility_differences(expected[key], actual[key], child)
                )
    elif expected != actual:
        differences.append(f"{prefix}: 历史={expected!r}，当前={actual!r}")
    return differences


class WanOrchestrator:
    def __init__(self, config: WanConfig) -> None:
        self.config = config
        self.cancel_event = threading.Event()
        self._previous_handlers: dict[int, Any] = {}

    def install_signal_handlers(self) -> None:
        def handle(signum: int, _frame: Any) -> None:
            LOGGER.warning("收到信号 %s，正在安全停止 WAN 任务", signum)
            self.cancel_event.set()

        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                self._previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, handle)
            except (OSError, ValueError):
                continue

    def restore_signal_handlers(self) -> None:
        for signum, handler in self._previous_handlers.items():
            try:
                signal.signal(signum, handler)
            except (OSError, ValueError):
                pass

    def _select_port(self) -> int:
        if is_port_available(self.config.server_host, self.config.port):
            return self.config.port
        if not self.config.auto_find_port:
            raise WanConfigError(
                f"WAN HTTP 端口 {self.config.port} 已被占用；不会终止其他进程"
            )
        port = find_available_port(self.config.server_host)
        LOGGER.warning(
            "WAN HTTP 端口 %s 已占用，本次自动使用 %s", self.config.port, port
        )
        return port

    def _allocate_paths(self, deployment: WanDeploymentConfig) -> WanArtifactPaths:
        stamp_time = datetime.now().astimezone().replace(microsecond=0)
        while True:
            timestamp = stamp_time.strftime("%Y-%m-%d-%H-%M-%S")
            paths = WanArtifactPaths(
                self.config.artifact_root,
                deployment.key,
                make_run_id(deployment.key, timestamp),
                timestamp,
            )
            if not paths.manifest_path.exists() and not paths.csv_path.exists():
                return paths
            stamp_time += timedelta(seconds=1)

    def _adapter_errors(
        self,
        deployment: WanDeploymentConfig,
        port: int,
        paths: WanArtifactPaths,
    ) -> tuple[WanServerAdapter, list[str]]:
        adapter = WanServerAdapter(self.config, deployment, port, paths)
        errors: list[str] = []
        capabilities = adapter.probe_capabilities()
        if not capabilities.available:
            errors.append(
                "无法读取 sglang serve --help: "
                + (capabilities.error or "未知错误")
            )
        try:
            adapter.build_command()
        except CapabilityError as exc:
            errors.append(str(exc))
        return adapter, errors

    def validate_only(self, deployments: Sequence[WanDeploymentConfig]) -> bool:
        all_valid = True
        for deployment in deployments:
            LOGGER.info("检查 WAN 部署 %s", deployment.display_name)
            issues = validate_wan_runtime(self.config, deployment)
            _log_issues(issues)
            timestamp = local_timestamp()
            paths = WanArtifactPaths(
                self.config.artifact_root,
                deployment.key,
                make_run_id(deployment.key, timestamp),
                timestamp,
            )
            _, adapter_errors = self._adapter_errors(
                deployment, self.config.port, paths
            )
            for error in adapter_errors:
                LOGGER.error("[cli_capability] %s", error)
            if _issues_have_errors(issues) or adapter_errors:
                all_valid = False
            else:
                LOGGER.info("WAN 部署 %s 配置及运行环境检查通过", deployment.display_name)
        return all_valid

    def dry_run(self, deployments: Sequence[WanDeploymentConfig]) -> None:
        timestamp = local_timestamp()
        print("DRY RUN：不会创建目录、启动服务或发送视频请求。")
        print(f"配置文件: {self.config.config_path}")
        print(
            "GPU: "
            f"backend={self.config.gpu_backend}, "
            f"visible_devices={self.config.gpu_visible_devices}"
        )
        print(f"数据目录: {self.config.dataset_path}")
        print(f"测试组合数/部署: {len(self.config.cases())}")
        for deployment in deployments:
            issues = validate_wan_static(self.config, deployment)
            _log_issues(issues)
            paths = WanArtifactPaths(
                self.config.artifact_root,
                deployment.key,
                make_run_id(deployment.key, timestamp),
                timestamp,
            )
            adapter = WanServerAdapter(self.config, deployment, self.config.port, paths)
            print("\n" + "=" * 72)
            print(f"部署: {deployment.display_name} (key={deployment.key})")
            print(f"模型路径: {deployment.model_path}")
            print(f"并行模式: {deployment.parallel_mode}")
            print(f"服务命令: {command_text(adapter.build_command())}")
            print(f"CSV: {paths.csv_path}")
            print(f"服务日志: {paths.server_log_path}")
            print(f"视频目录: {paths.output_dir}")
            for index, case in enumerate(self.config.cases(), start=1):
                payload = case.to_dict()
                payload["case_id"] = _case_id(deployment, case)
                print(f"[{index:03d}] {json.dumps(payload, ensure_ascii=False)}")

    def _initial_manifest(
        self,
        *,
        deployment: WanDeploymentConfig,
        paths: WanArtifactPaths,
        port: int,
        server_command: Sequence[str],
        inputs: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        compatibility = _compatibility_payload(self.config, deployment, inputs)
        return {
            "run_id": paths.run_id,
            "timestamp": paths.timestamp,
            "deployment": deployment.compatibility_dict(),
            "deployment_key": deployment.key,
            "deployment_name": deployment.display_name,
            "model_path": deployment.model_path,
            "parallel_mode": deployment.parallel_mode,
            "environment": collect_wan_environment(self.config),
            "configured_port": self.config.port,
            "actual_port": port,
            "server_host": self.config.server_host,
            "client_host": self.config.client_host,
            "server_command": list(server_command),
            "server_command_text": command_text(server_command),
            "dataset_path": str(self.config.dataset_path),
            "dataset_inputs": [dict(item) for item in inputs],
            "test_matrix": [case.to_dict() for case in self.config.cases()],
            "start_time": iso_now(),
            "end_time": "",
            "csv_path": str(paths.csv_path),
            "failures_path": str(paths.failures_path),
            "server_log_path": str(paths.server_log_path),
            "benchmark_log_dir": str(paths.benchmark_log_dir),
            "output_dir": str(paths.output_dir),
            "status_path": str(paths.status_path),
            "config_snapshot_path": str(paths.config_snapshot_path),
            "successful_cases": 0,
            "failed_cases": 0,
            "case_results": [],
            "final_status": "starting",
            "error": "",
            "compatibility": compatibility,
            "compatibility_hash": _compatibility_hash(compatibility),
            "resume_count": 0,
        }

    def _load_resume(
        self,
        run_id: str,
    ) -> tuple[dict[str, Any], WanDeploymentConfig, WanArtifactPaths]:
        manifest_path = self.config.artifact_root / "manifests" / f"{run_id}.json"
        if not manifest_path.is_file():
            raise WanConfigError(f"找不到 WAN 恢复任务 manifest: {manifest_path}")
        manifest = read_json(manifest_path)
        deployment_key = str(manifest.get("deployment_key", ""))
        deployments = select_deployments(self.config, deployment_key)
        deployment = deployments[0]
        images = discover_images(self.config.dataset_path)
        if not images:
            raise WanConfigError(f"恢复任务时数据目录为空: {self.config.dataset_path}")
        inputs = _input_metadata(images)
        expected = manifest.get("compatibility")
        if not isinstance(expected, Mapping):
            raise WanConfigError("历史 WAN manifest 缺少 compatibility")
        actual = _compatibility_payload(self.config, deployment, inputs)
        differences = _compatibility_differences(expected, actual)
        if differences:
            detail = "\n".join(f"- {item}" for item in differences[:30])
            raise WanConfigError(f"当前 WAN 配置与恢复任务不兼容:\n{detail}")
        timestamp = str(manifest.get("timestamp", ""))
        if not timestamp:
            raise WanConfigError("历史 WAN manifest 缺少 timestamp")
        paths = WanArtifactPaths(
            self.config.artifact_root,
            deployment.key,
            run_id,
            timestamp,
        )
        return manifest, deployment, paths

    def find_resume_candidate(self, requested_case: str | None = None) -> str:
        manifest_dir = self.config.artifact_root / "manifests"
        candidates: list[tuple[float, str]] = []
        if manifest_dir.is_dir():
            for path in manifest_dir.glob("*.json"):
                if path.name.endswith("_config.json"):
                    continue
                try:
                    payload = read_json(path)
                except ValueError:
                    continue
                if payload.get("final_status") == "completed":
                    continue
                key = str(payload.get("deployment_key", ""))
                name = str(payload.get("deployment_name", ""))
                if requested_case and requested_case not in {key, name}:
                    continue
                run_id = str(payload.get("run_id", ""))
                if run_id:
                    candidates.append((path.stat().st_mtime, run_id))
        if not candidates:
            raise WanConfigError("没有找到可恢复的 WAN 任务")
        return max(candidates)[1]

    @staticmethod
    def _build_requests(
        case: WanBenchmarkCase,
        images: Sequence[Path],
        *,
        prefix: str,
        count: int | None = None,
        inference_steps: int | None = None,
    ) -> tuple[WanVideoRequest, ...]:
        request_count = case.num_prompts if count is None else count
        workload = case.workload
        return tuple(
            WanVideoRequest(
                request_id=f"{safe_component(prefix)}-{index + 1:04d}",
                input_reference=images[index % len(images)],
                prompt=images[index % len(images)].stem,
                width=workload.width,
                height=workload.height,
                num_frames=workload.num_frames,
                num_inference_steps=(
                    workload.num_inference_steps
                    if inference_steps is None
                    else inference_steps
                ),
                fps=workload.fps,
                seed=workload.seed,
            )
            for index in range(request_count)
        )

    def _client_config(
        self,
        adapter: WanServerAdapter,
        *,
        max_concurrency: int,
        request_rate: str,
        output_base_dir: Path,
    ) -> WanClientConfig:
        return WanClientConfig(
            base_url=adapter.base_url,
            max_concurrency=max_concurrency,
            request_rate=request_rate,
            poll_interval_s=self.config.poll_interval_s,
            request_timeout_s=self.config.request_timeout_s,
            schedule_seed=42,
            output_base_dir=output_base_dir,
            require_local_output_exists=True,
        )

    def _run_warmup(
        self,
        adapter: WanServerAdapter,
        paths: WanArtifactPaths,
        images: Sequence[Path],
        case: WanBenchmarkCase,
    ) -> None:
        if self.config.warmup_requests <= 0:
            return
        requests = self._build_requests(
            case,
            images,
            prefix=f"{paths.run_id}-warmup",
            count=self.config.warmup_requests,
            inference_steps=self.config.warmup_num_inference_steps,
        )
        result = asyncio.run(
            run_benchmark(
                requests,
                self._client_config(
                    adapter,
                    max_concurrency=1,
                    request_rate="inf",
                    output_base_dir=paths.output_dir,
                ),
                cancel_event=self.cancel_event,
            )
        )
        request_path = paths.raw_result_dir / f"{paths.run_id}_warmup_requests.jsonl"
        summary_path = paths.raw_result_dir / f"{paths.run_id}_warmup_summary.json"
        WanResultWriter.write_request_records(request_path, result.results)
        WanResultWriter.write_summary(summary_path, result)
        if result.cancelled:
            raise WanRunCancelled("WAN 预热被取消")
        if not result.strict_success:
            raise RuntimeError(f"WAN 轻量预热失败，详情: {summary_path}")

    def _run_case(
        self,
        *,
        deployment: WanDeploymentConfig,
        case: WanBenchmarkCase,
        adapter: WanServerAdapter,
        managed_process: Any,
        paths: WanArtifactPaths,
        images: Sequence[Path],
        writer: WanResultWriter,
    ) -> tuple[bool, dict[str, Any]]:
        case_key = _case_id(deployment, case)
        stem = _case_stem(deployment, case, paths.timestamp)
        request_path = paths.raw_result_dir / f"{stem}_requests.jsonl"
        summary_path = paths.raw_result_dir / f"{stem}_summary.json"
        requests = self._build_requests(case, images, prefix=stem)
        result: WanBenchmarkResult = asyncio.run(
            run_benchmark(
                requests,
                self._client_config(
                    adapter,
                    max_concurrency=case.max_concurrency,
                    request_rate=case.request_rate,
                    output_base_dir=paths.output_dir,
                ),
                cancel_event=self.cancel_event,
            )
        )
        WanResultWriter.write_request_records(request_path, result.results)
        WanResultWriter.write_summary(summary_path, result)
        if not managed_process.alive:
            fatal = adapter.scan_fatal_error(paths.server_log_path)
            detail = fatal[1] if fatal else ""
            raise WanServerStartupError(
                "WAN 服务在测试请求完成后提前退出，"
                f"return_code={managed_process.process.returncode}\n{detail}"
            )
        metadata = {
            "case_key": case_key,
            "case_name": deployment.display_name,
            "deployment_key": deployment.key,
            "model_path": deployment.model_path,
            "parallel_mode": deployment.parallel_mode,
            "num_gpus": deployment.num_gpus,
            "sp_degree": deployment.sp_degree,
            "ulysses_degree": deployment.ulysses_degree,
            "ring_degree": deployment.ring_degree,
            "cfg_parallel": deployment.cfg_parallel,
            "fsdp_inference": deployment.fsdp_inference,
            "workload_key": case.workload.key,
            "width": case.workload.width,
            "height": case.workload.height,
            "num_frames": case.workload.num_frames,
            "num_inference_steps": case.workload.num_inference_steps,
            "fps": case.workload.fps,
            "seed": case.workload.seed,
            "num_prompts": case.num_prompts,
            "request_rate": case.request_rate,
            "max_concurrency": case.max_concurrency,
            "num_outputs_per_prompt": 1,
            "request_records_path": str(request_path),
            "summary_path": str(summary_path),
        }
        record = {
            **metadata,
            "strict_success": result.strict_success,
            "cancelled": result.cancelled,
            "metrics": result.metrics.as_dict(),
        }
        if result.cancelled:
            raise WanRunCancelled(f"WAN 测试组合 {case_key} 被取消")
        if result.strict_success:
            writer.append_success(case_key, metadata, result.metrics)
            return True, record
        errors = [item.error for item in result.results if item.error]
        failure = {
            **record,
            "error_type": "WanBenchmarkFailure",
            "error": "; ".join(errors[:10]) or "存在未完成或无输出的视频请求",
        }
        writer.append_failure(failure)
        return False, failure

    def run_deployment(
        self,
        deployment: WanDeploymentConfig,
        *,
        resume_manifest: dict[str, Any] | None = None,
        resume_paths: WanArtifactPaths | None = None,
    ) -> WanDeploymentRunResult:
        issues = validate_wan_runtime(self.config, deployment)
        _log_issues(issues)
        if _issues_have_errors(issues):
            raise WanConfigError(f"WAN 部署 {deployment.display_name} 运行环境检查失败")

        images = discover_images(self.config.dataset_path)
        if not images:
            raise WanConfigError(f"WAN 数据目录没有可用图片: {self.config.dataset_path}")
        inputs = _input_metadata(images)
        port = self._select_port()
        if resume_manifest is not None and resume_paths is not None:
            manifest = dict(resume_manifest)
            paths = resume_paths
            paths.create_directories()
            manifest["resume_count"] = int(manifest.get("resume_count", 0)) + 1
            manifest["last_resume_time"] = iso_now()
            manifest["actual_port"] = port
        else:
            paths = self._allocate_paths(deployment)
            paths.create_directories()
            shutil.copy2(self.config.config_path, paths.config_snapshot_path)
            manifest = {}

        writer = WanResultWriter(paths.csv_path, paths.failures_path)
        case_ids = [_case_id(deployment, case) for case in self.config.cases()]
        completed_before = sum(writer.is_completed(key) for key in case_ids)
        status = StatusStore(
            paths.status_path,
            RunStatus(
                run_id=paths.run_id,
                model=deployment.display_name,
                total_cases=len(case_ids),
                completed_cases=completed_before,
                message="准备 WAN 服务",
            ),
        )
        status.update()

        if completed_before == len(case_ids):
            status.update(stage="completed", message="所有 WAN 组合已完成，无需重启服务")
            manifest.update(
                {
                    "end_time": iso_now(),
                    "successful_cases": completed_before,
                    "failed_cases": 0,
                    "final_status": "completed",
                }
            )
            atomic_write_json(paths.manifest_path, manifest)
            return WanDeploymentRunResult(
                deployment.display_name,
                "completed",
                paths.csv_path,
                completed_before,
                0,
            )

        adapter, adapter_errors = self._adapter_errors(deployment, port, paths)
        try:
            server_command = adapter.build_command()
        except CapabilityError:
            # Preserve the intended command in the failure manifest even when
            # the probed CLI lacks a required option.
            server_command = WanServerAdapter(
                self.config, deployment, port, paths
            ).build_command()
        if not manifest:
            manifest = self._initial_manifest(
                deployment=deployment,
                paths=paths,
                port=port,
                server_command=server_command,
                inputs=inputs,
            )
        else:
            manifest.update(
                {
                    "server_command": server_command,
                    "server_command_text": command_text(server_command),
                    "final_status": "starting",
                    "error": "",
                }
            )
        manifest["cli_capability_errors"] = list(adapter_errors)
        atomic_write_json(paths.manifest_path, manifest)

        if adapter_errors:
            error_message = "；".join(adapter_errors)
            writer.append_failure(
                {
                    "deployment_key": deployment.key,
                    "deployment": deployment.display_name,
                    "error_type": "CliCapabilityError",
                    "error": error_message,
                    "server_command": server_command,
                }
            )
            status.update(stage="failed", message=error_message)
            manifest.update(
                {
                    "end_time": iso_now(),
                    "successful_cases": completed_before,
                    "failed_cases": 0,
                    "final_status": "failed",
                    "error": error_message,
                }
            )
            atomic_write_json(paths.manifest_path, manifest)
            return WanDeploymentRunResult(
                deployment.display_name,
                "failed",
                paths.csv_path,
                completed_before,
                0,
            )

        process_manager = ProcessManager(paths.pid_path)
        outcome = "failed"
        error_message = ""
        try:
            status.update(stage="starting", message="启动 SGLang WAN 服务")
            managed = process_manager.start(
                server_command,
                log_path=paths.server_log_path,
                env=self.config.runtime_environment(),
                cwd=self.config.config_path.parent,
                metadata={
                    "run_id": paths.run_id,
                    "deployment_key": deployment.key,
                    "deployment": deployment.display_name,
                    "host": self.config.server_host,
                    "port": port,
                },
            )
            status.update(
                stage="health_check",
                server_pid=managed.pid,
                server_pgid=managed.pgid,
                message="等待 health 和完整就绪日志标志",
            )
            adapter.wait_until_ready(managed, cancel_event=self.cancel_event)
            manifest["model_info"] = adapter.model_info()
            atomic_write_json(paths.manifest_path, manifest)

            status.update(stage="warming_up", message="执行1-step WAN预热")
            self._run_warmup(
                adapter, paths, images, self.config.cases()[0]
            )

            for case in self.config.cases():
                case_key = _case_id(deployment, case)
                if writer.is_completed(case_key):
                    LOGGER.info("跳过已完成 WAN 组合: %s", case_key)
                    continue
                if self.cancel_event.is_set():
                    raise WanRunCancelled("收到取消信号")
                if not managed.alive:
                    fatal = adapter.scan_fatal_error(paths.server_log_path)
                    detail = fatal[1] if fatal else ""
                    raise WanServerStartupError(
                        f"WAN 服务在测试组合前退出，return_code={managed.process.returncode}\n{detail}"
                    )
                status.update(
                    stage="benchmarking",
                    current_case=case.to_dict(),
                    message=f"执行 WAN 组合 {case_key}",
                )
                LOGGER.info("执行 WAN benchmark: %s", case_key)
                succeeded, record = self._run_case(
                    deployment=deployment,
                    case=case,
                    adapter=adapter,
                    managed_process=managed,
                    paths=paths,
                    images=images,
                    writer=writer,
                )
                manifest.setdefault("case_results", []).append(record)
                if succeeded:
                    status.increment_completed()
                else:
                    status.increment_failed()
                manifest["successful_cases"] = status.status.completed_cases
                manifest["failed_cases"] = status.status.failed_cases
                atomic_write_json(paths.manifest_path, manifest)
                if not succeeded and self.config.fail_fast:
                    break

            if not managed.alive:
                fatal = adapter.scan_fatal_error(paths.server_log_path)
                detail = fatal[1] if fatal else ""
                raise WanServerStartupError(
                    "WAN 服务在部署完成前提前退出，"
                    f"return_code={managed.process.returncode}\n{detail}"
                )
            if self.cancel_event.is_set():
                outcome = "cancelled"
            elif status.status.completed_cases == status.status.total_cases:
                outcome = "completed"
            else:
                outcome = "failed"
        except WanRunCancelled as exc:
            outcome = "cancelled"
            error_message = str(exc)
            LOGGER.warning("WAN 部署 %s 已取消: %s", deployment.display_name, exc)
        except Exception as exc:
            outcome = "failed"
            error_message = str(exc)
            LOGGER.exception("WAN 部署 %s 运行失败", deployment.display_name)
            writer.append_failure(
                {
                    "deployment_key": deployment.key,
                    "deployment": deployment.display_name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "server_log_path": str(paths.server_log_path),
                }
            )
        finally:
            try:
                status.update(stage="stopping", message="停止本任务的 WAN 服务进程组")
            except Exception:
                LOGGER.exception("更新 WAN stopping 状态失败")
            try:
                process_manager.stop(self.config.stop_timeout_s)
            except Exception as exc:
                LOGGER.exception("停止 WAN 服务进程组失败")
                if not error_message:
                    error_message = f"停止服务失败: {exc}"
                if outcome == "completed":
                    outcome = "failed"

        final_message = {
            "completed": "WAN 测试完成",
            "cancelled": "WAN 测试已取消",
            "failed": "WAN 测试失败",
        }[outcome]
        status.update(
            stage=outcome,
            current_case=None,
            server_pid=0,
            server_pgid=0,
            message=error_message or final_message,
        )
        manifest.update(
            {
                "end_time": iso_now(),
                "successful_cases": status.status.completed_cases,
                "failed_cases": status.status.failed_cases,
                "final_status": outcome,
                "error": error_message,
            }
        )
        atomic_write_json(paths.manifest_path, manifest)
        return WanDeploymentRunResult(
            deployment.display_name,
            outcome,
            paths.csv_path,
            status.status.completed_cases,
            status.status.failed_cases,
        )


def build_parser() -> argparse.ArgumentParser:
    default_config = (
        Path(__file__).resolve().parents[1]
        / "wan2.2-i2v-a14b-sgl"
        / "config.sh"
    )
    parser = argparse.ArgumentParser(description="WAN2.2 I2V 自动化性能测试")
    parser.add_argument("--config", default=str(default_config), help="WAN Bash 配置文件")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只显示命令和测试矩阵")
    mode.add_argument(
        "--validate-only", action="store_true", help="只执行配置和运行环境检查"
    )
    parser.add_argument("--case", help="只运行指定 CASE_KEY 或唯一展示名")
    parser.add_argument("--resume", metavar="RUN_ID", help="恢复指定 WAN run_id")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    try:
        config = load_wan_config(args.config)
        orchestrator = WanOrchestrator(config)
        resume_id = args.resume
        if config.resume and not resume_id and not args.dry_run and not args.validate_only:
            resume_id = orchestrator.find_resume_candidate(args.case)

        if resume_id:
            manifest, resume_deployment, paths = orchestrator._load_resume(resume_id)
            if args.case and args.case not in {
                resume_deployment.key,
                resume_deployment.display_name,
            }:
                raise WanConfigError("--case 与 --resume 指向的 WAN 部署不一致")
            deployments = (resume_deployment,)
        else:
            manifest = None
            paths = None
            deployments = select_deployments(config, args.case)

        if args.dry_run:
            orchestrator.dry_run(deployments)
            return 0
        if args.validate_only:
            return 0 if orchestrator.validate_only(deployments) else 2

        orchestrator.install_signal_handlers()
        results: list[WanDeploymentRunResult] = []
        try:
            for index, deployment in enumerate(deployments):
                if orchestrator.cancel_event.is_set():
                    break
                LOGGER.info(
                    "开始 WAN 部署 %s (%s/%s)",
                    deployment.display_name,
                    index + 1,
                    len(deployments),
                )
                result = orchestrator.run_deployment(
                    deployment,
                    resume_manifest=manifest if index == 0 else None,
                    resume_paths=paths if index == 0 else None,
                )
                results.append(result)
                LOGGER.info(
                    "WAN 部署 %s: status=%s, success=%s, failed=%s, csv=%s",
                    result.deployment,
                    result.final_status,
                    result.completed_cases,
                    result.failed_cases,
                    result.csv_path,
                )
                if result.final_status in {"failed", "cancelled"} and config.fail_fast:
                    break
        finally:
            orchestrator.restore_signal_handlers()

        if not results:
            return 130 if orchestrator.cancel_event.is_set() else 1
        if any(result.final_status == "cancelled" for result in results):
            return 130
        if any(not result.successful for result in results):
            return 1
        return 0
    except WanConfigError as exc:
        LOGGER.error("WAN 配置错误: %s", exc)
        return 2
    except KeyboardInterrupt:
        LOGGER.warning("用户中断 WAN 测试")
        return 130
    except Exception as exc:
        LOGGER.error("未处理 WAN 错误: %s", exc)
        LOGGER.debug("%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
