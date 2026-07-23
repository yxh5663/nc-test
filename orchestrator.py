#!/usr/bin/env python3
"""End-to-end lifecycle orchestrator for LLM serving performance runs."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import sys
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from adapters.base import CapabilityError, command_text
from adapters.factory import (
    BenchmarkAdapterType,
    ServerAdapterType,
    create_adapters,
)
from adapters.sglang_server import ServerStartupError
from benchmark.early_stop import (
    LatencyEarlyStopEvaluation,
    evaluate_latency_early_stop,
)
from benchmark.metrics import BenchmarkMetrics
from benchmark.parser import parse_benchmark_result
from benchmark.result_writer import ResultWriter
from benchmark.runner import BenchmarkExecution, BenchmarkRunner
from utils.config import (
    AppConfig,
    BenchmarkCase,
    COMPATIBILITY_SCHEMA_VERSION,
    ConfigError,
    ModelConfig,
    diff_compatibility,
    load_config,
    select_models,
)
from utils.environment import (
    ValidationIssue,
    collect_environment,
    find_available_port,
    is_port_available,
    validate_runtime,
    validate_static,
)
from utils.logging import configure_logging
from utils.naming import (
    ArtifactPaths,
    benchmark_stem,
    iso_now,
    local_timestamp,
    make_run_id,
    safe_component,
)
from utils.process import ProcessManager
from utils.status import RunStatus, StatusStore, atomic_write_json, read_json


LOGGER = logging.getLogger("orchestrator")

_RUNTIME_COMPATIBILITY_FIELDS = (
    "python_version",
    "framework_version",
    "pytorch_version",
    "gpu_backend",
    "accelerator_version",
    "gpu_driver_version",
)


def _runtime_compatibility(environment: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only runtime identity that can materially change inference results."""

    return {name: environment.get(name, "") for name in _RUNTIME_COMPATIBILITY_FIELDS}


class RunCancelled(RuntimeError):
    """Raised after SIGINT/SIGTERM so scoped cleanup can finish."""


@dataclass(frozen=True)
class ModelRunResult:
    model: str
    run_id: str
    final_status: str
    csv_path: Path
    completed_cases: int
    failed_cases: int
    error: str = ""
    skipped_cases: int = 0

    @property
    def successful(self) -> bool:
        return self.final_status == "completed"


def _issues_have_errors(issues: Iterable[ValidationIssue]) -> bool:
    return any(issue.severity == "error" for issue in issues)


def _log_issues(issues: Iterable[ValidationIssue]) -> None:
    for issue in issues:
        message = f"[{issue.code}] {issue.message}"
        if issue.severity == "error":
            LOGGER.error(message)
        else:
            LOGGER.warning(message)


def _case_context(model: ModelConfig, case: BenchmarkCase) -> dict[str, Any]:
    return {"model": model.display_name, **case.to_dict()}


def _failure_payload(
    model: ModelConfig,
    case: BenchmarkCase,
    *,
    error_type: str,
    error_message: str,
    return_code: int | None,
    log_path: Path,
    server_alive: bool,
    command: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        **_case_context(model, case),
        "error_type": error_type,
        "error_message": error_message,
        "return_code": return_code,
        "log_path": str(log_path),
        "timestamp": iso_now(),
        "server_alive": server_alive,
        "command": list(command),
    }
    if extra:
        payload.update(extra)
    return payload


def _case_key_from_payload(
    payload: Mapping[str, Any],
) -> tuple[int, int, str, int, int]:
    try:
        case = BenchmarkCase(
            input_len=int(payload["input"]),
            output_len=int(payload["output"]),
            request_rate=str(payload["request_rate"]),
            max_concurrency=int(payload["max_concurrency"]),
            num_prompts=int(payload["num_prompts"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError("manifest 中的提前停止组合格式无效") from exc
    return case.key


def _early_stop_skipped_keys(
    manifest: Mapping[str, Any],
    configured_cases: Sequence[BenchmarkCase],
) -> set[tuple[int, int, str, int, int]]:
    raw_cases = manifest.get("early_stop_skipped_cases", [])
    if raw_cases is None:
        return set()
    if not isinstance(raw_cases, list):
        raise ConfigError("manifest 的 early_stop_skipped_cases 必须是列表")
    configured_keys = {case.key for case in configured_cases}
    skipped: set[tuple[int, int, str, int, int]] = set()
    for payload in raw_cases:
        if not isinstance(payload, Mapping):
            raise ConfigError("manifest 的提前停止组合必须是对象")
        key = _case_key_from_payload(payload)
        if key not in configured_keys:
            raise ConfigError("manifest 的提前停止组合不在当前测试矩阵中")
        skipped.add(key)
    return skipped


def _early_stop_summary(evaluation: LatencyEarlyStopEvaluation) -> str:
    parts = []
    for item in evaluation.comparisons:
        value = "missing" if item.value_ms is None else f"{item.value_ms:g}ms"
        parts.append(
            f"{item.metric.upper()}={value}>{item.threshold_ms:g}ms:"
            f"{str(item.exceeded).lower()}"
        )
    return f" {evaluation.operator.upper()} ".join(parts)


def _early_stop_event(
    case: BenchmarkCase,
    evaluation: LatencyEarlyStopEvaluation,
    skipped_cases: Sequence[BenchmarkCase],
    *,
    reconstructed_on_resume: bool = False,
) -> dict[str, Any]:
    return {
        "timestamp": iso_now(),
        "round": {
            "input": case.input_len,
            "output": case.output_len,
            "request_rate": case.request_rate,
        },
        "trigger_case": case.to_dict(),
        "evaluation": evaluation.to_dict(),
        "skipped_cases": [candidate.to_dict() for candidate in skipped_cases],
        "reconstructed_on_resume": reconstructed_on_resume,
    }


class Orchestrator:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cancel_event = threading.Event()
        self._previous_handlers: dict[int, Any] = {}

    def install_signal_handlers(self) -> None:
        def handle(signum: int, _frame: Any) -> None:
            LOGGER.warning("收到信号 %s，正在安全停止当前任务", signum)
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
            raise ConfigError(
                f"端口 {self.config.port} 已被其他进程占用；不会自动终止该进程"
            )
        port = find_available_port(self.config.server_host)
        LOGGER.warning("端口 %s 已占用，本次使用自动分配端口 %s", self.config.port, port)
        return port

    def _allocate_paths(self, model: ModelConfig) -> ArtifactPaths:
        stamp_time = datetime.now().astimezone().replace(microsecond=0)
        while True:
            timestamp = stamp_time.strftime("%Y-%m-%d-%H-%M-%S")
            paths = ArtifactPaths(
                self.config.artifact_root,
                model.display_name,
                make_run_id(model.display_name, timestamp),
                timestamp,
            )
            if not paths.manifest_path.exists() and not paths.csv_path.exists():
                return paths
            stamp_time += timedelta(seconds=1)

    def _validate_adapters(
        self, model: ModelConfig, port: int
    ) -> tuple[ServerAdapterType, BenchmarkAdapterType, list[str]]:
        errors: list[str] = []
        server, benchmark = create_adapters(self.config, model, port)
        server_caps = server.probe_capabilities()
        if not server_caps.available:
            errors.append(
                f"无法读取 {self.config.framework} 服务 CLI --help: "
                + (server_caps.error or "未知错误")
            )
        benchmark_caps = benchmark.probe_capabilities()
        if not benchmark_caps.available:
            errors.append(
                f"无法读取 {self.config.framework} benchmark CLI --help: "
                + (benchmark_caps.error or "未知错误")
            )
        try:
            server.build_command()
        except CapabilityError as exc:
            errors.append(str(exc))
        try:
            benchmark.build_command(
                self.config.cases()[0],
                self.config.artifact_root / "logs" / "benchmark" / "raw",
                "capability-check",
            )
        except CapabilityError as exc:
            errors.append(str(exc))
        return server, benchmark, errors

    def validate_only(self, models: Sequence[ModelConfig]) -> bool:
        all_valid = True
        for model in models:
            LOGGER.info("检查模型 %s", model.display_name)
            issues = validate_runtime(self.config, model)
            _log_issues(issues)
            _, _, adapter_errors = self._validate_adapters(model, self.config.port)
            for error in adapter_errors:
                LOGGER.error("[cli_capability] %s", error)
            if _issues_have_errors(issues) or adapter_errors:
                all_valid = False
            else:
                LOGGER.info("模型 %s 的配置和运行环境检查通过", model.display_name)
        return all_valid

    def dry_run(self, models: Sequence[ModelConfig]) -> None:
        timestamp = local_timestamp()
        print("DRY RUN：不会创建目录、启动服务或执行 benchmark。")
        print(f"配置文件: {self.config.config_path}")
        print(
            "GPU: "
            f"backend={self.config.gpu_backend}, "
            f"visible_devices={self.config.gpu_visible_devices}, "
            f"memory_fraction={self.config.gpu_memory_fraction}"
        )
        print(
            "统一环境变量: "
            + json.dumps(
                self.config.manifest_environment(), ensure_ascii=False, sort_keys=True
            )
        )
        print(
            "延迟提前停止: "
            + json.dumps(
                self.config.latency_early_stop.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        for model in models:
            static_issues = validate_static(self.config, model)
            _log_issues(static_issues)
            paths = ArtifactPaths(
                self.config.artifact_root,
                model.display_name,
                make_run_id(model.display_name, timestamp),
                timestamp,
            )
            server, benchmark = create_adapters(
                self.config, model, self.config.port
            )
            print("\n" + "=" * 72)
            print(f"模型: {model.display_name} (key={model.key})")
            print(f"模型路径: {model.model_path} [exists={Path(model.model_path).exists()}]")
            print(
                f"tokenizer: {model.tokenizer_path} "
                f"[exists={Path(model.tokenizer_path).exists()}]"
            )
            print(f"served model name: {model.served_model_name}")
            print(f"并行模式: {model.parallel_mode}")
            print(f"SERVER_HOST={self.config.server_host}")
            print(f"CLIENT_HOST={self.config.client_host}")
            print(f"服务命令: {command_text(server.build_command())}")
            print(f"CSV: {paths.csv_path}")
            print(f"服务日志目录: {paths.server_log_dir}")
            print(f"benchmark 日志目录: {paths.benchmark_log_dir}")
            print(f"测试组合数: {len(self.config.cases())}")
            for index, case in enumerate(self.config.cases(), start=1):
                stem = benchmark_stem(
                    model.display_name,
                    model.parallel_mode,
                    case.request_rate,
                    case.max_concurrency,
                    case.input_len,
                    case.output_len,
                    timestamp,
                )
                built = benchmark.build_command(case, paths.raw_result_dir, stem)
                print(
                    f"[{index:03d}] {json.dumps(case.to_dict(), ensure_ascii=False)}\n"
                    f"      {command_text(built.command)}\n"
                    f"      log={paths.benchmark_log_dir / (stem + '.log')}"
                )

    def _initial_manifest(
        self,
        *,
        model: ModelConfig,
        paths: ArtifactPaths,
        port: int,
        server_command: Sequence[str],
        server_log: Path,
    ) -> dict[str, Any]:
        environment = collect_environment(self.config)
        runtime = _runtime_compatibility(environment)
        compatibility = self.config.compatibility_dict(model, runtime=runtime)
        return {
            "run_id": paths.run_id,
            "timestamp": paths.timestamp,
            "model": model.compatibility_dict(),
            "model_name": model.display_name,
            "model_path": model.model_path,
            "tokenizer_path": model.tokenizer_path,
            "served_model_name": model.served_model_name,
            "framework": self.config.framework,
            "framework_version": environment["framework_version"],
            "environment": environment,
            "tp": model.tp,
            "pp": model.pp,
            "dp": model.dp,
            "ep": model.ep,
            "gpu_count": model.gpu_count,
            "parallel_mode": model.parallel_mode,
            "gpu_memory_fraction": self.config.gpu_memory_fraction,
            "max_model_len": self.config.max_model_len,
            "server_host": self.config.server_host,
            "client_host": self.config.client_host,
            "configured_port": self.config.port,
            "actual_port": port,
            "server_command": list(server_command),
            "server_command_text": command_text(server_command),
            "test_matrix": [case.to_dict() for case in self.config.cases()],
            "latency_early_stop": self.config.latency_early_stop.to_dict(),
            "early_stop_events": [],
            "early_stop_skipped_cases": [],
            "start_time": iso_now(),
            "end_time": "",
            "csv_path": str(paths.csv_path),
            "failures_path": str(paths.failures_path),
            "server_log_path": str(server_log),
            "benchmark_log_dir": str(paths.benchmark_log_dir),
            "status_path": str(paths.status_path),
            "config_snapshot_path": str(paths.config_snapshot_path),
            "successful_cases": 0,
            "failed_cases": 0,
            "skipped_cases": 0,
            "final_status": "starting",
            "error": "",
            "compatibility": compatibility,
            "compatibility_hash": self.config.compatibility_hash(
                model, runtime=runtime
            ),
            "resume_count": 0,
        }

    def _load_resume(
        self, run_id: str
    ) -> tuple[dict[str, Any], ModelConfig, ArtifactPaths]:
        manifest_path = self.config.artifact_root / "manifests" / f"{run_id}.json"
        if not manifest_path.is_file():
            raise ConfigError(f"找不到恢复任务 manifest: {manifest_path}")
        manifest = read_json(manifest_path)
        model_data = manifest.get("model")
        if not isinstance(model_data, dict):
            raise ConfigError("历史 manifest 缺少 model 配置")
        key = str(model_data.get("key", ""))
        try:
            model = next(item for item in self.config.models if item.key == key)
        except StopIteration as exc:
            raise ConfigError(f"当前 config.sh 不包含历史模型 key={key!r}") from exc
        expected = manifest.get("compatibility")
        if not isinstance(expected, dict):
            raise ConfigError("历史 manifest 缺少 compatibility，不能安全恢复")
        expected = dict(expected)
        if expected.get("schema_version") != COMPATIBILITY_SCHEMA_VERSION:
            raise ConfigError(
                "历史 manifest 使用旧版 compatibility schema，无法确认实验参数和"
                "运行时版本一致；请开始新任务，不要继续写入旧 CSV"
            )
        if not isinstance(expected.get("runtime"), Mapping):
            raise ConfigError(
                "历史 manifest 缺少运行时版本指纹，不能安全恢复；请开始新任务"
            )
        if (
            "latency_early_stop" not in expected
            and not self.config.latency_early_stop.enabled
        ):
            # Manifests written before this feature are equivalent to the new
            # default-disabled policy and remain safely resumable.
            expected["latency_early_stop"] = (
                self.config.latency_early_stop.to_dict()
            )
        current_environment = collect_environment(self.config)
        actual = self.config.compatibility_dict(
            model,
            runtime=_runtime_compatibility(current_environment),
        )
        differences = diff_compatibility(expected, actual)
        if differences:
            preview = "\n".join(f"- {item}" for item in differences[:20])
            raise ConfigError("当前配置与历史任务不兼容，拒绝恢复:\n" + preview)
        timestamp = str(manifest.get("timestamp", ""))
        if not timestamp:
            raise ConfigError("历史 manifest 缺少 timestamp")
        paths = ArtifactPaths(
            self.config.artifact_root, model.display_name, run_id, timestamp
        )
        if not paths.config_snapshot_path.is_file():
            raise ConfigError(f"历史配置快照不存在: {paths.config_snapshot_path}")
        return manifest, model, paths

    def find_resume_candidate(self, requested_model: str | None = None) -> str:
        manifest_dir = self.config.artifact_root / "manifests"
        candidates: list[tuple[float, str]] = []
        if manifest_dir.is_dir():
            for path in manifest_dir.glob("*.json"):
                try:
                    payload = read_json(path)
                except ValueError:
                    continue
                if payload.get("final_status") == "completed":
                    continue
                model_name = str(payload.get("model_name", ""))
                model_key = str((payload.get("model") or {}).get("key", ""))
                if requested_model and requested_model not in {model_name, model_key}:
                    continue
                candidates.append((path.stat().st_mtime, str(payload.get("run_id", ""))))
        if not candidates:
            raise ConfigError("RESUME=true，但未找到兼容的未完成任务；请显式指定 --resume RUN_ID")
        return max(candidates)[1]

    def _structured_paths(
        self, expected: Path | None, raw_dir: Path, stem: str
    ) -> tuple[Path, ...]:
        paths: list[Path] = []
        if expected is not None and expected.is_file():
            paths.append(expected)
        for pattern in (f"{stem}*.json", f"{stem}*.jsonl"):
            for candidate in sorted(raw_dir.glob(pattern)):
                if candidate not in paths:
                    paths.append(candidate)
        return tuple(paths)

    def _run_benchmark_case(
        self,
        *,
        model: ModelConfig,
        case: BenchmarkCase,
        paths: ArtifactPaths,
        adapter: BenchmarkAdapterType,
        runner: BenchmarkRunner,
        process_manager: ProcessManager,
        writer: ResultWriter,
        status: StatusStore,
    ) -> BenchmarkMetrics | None:
        case_timestamp = local_timestamp()
        stem = benchmark_stem(
            model.display_name,
            model.parallel_mode,
            case.request_rate,
            case.max_concurrency,
            case.input_len,
            case.output_len,
            case_timestamp,
        )
        log_path = paths.benchmark_log_dir / f"{stem}.log"
        built = adapter.build_command(case, paths.raw_result_dir, stem)
        LOGGER.info("执行 benchmark: %s", command_text(built.command))
        execution = runner.run(
            built.command,
            log_path=log_path,
            env=self.config.runtime_environment(),
            cwd=self.config.config_path.parent,
            cancel_event=self.cancel_event,
        )
        managed = process_manager.managed
        server_alive = bool(managed and managed.alive)
        if execution.cancelled:
            raise RunCancelled("benchmark 被用户中断")
        if execution.timed_out or execution.return_code != 0:
            error_type = "benchmark_timeout" if execution.timed_out else "benchmark_failed"
            message = (
                f"benchmark 超过 {self.config.request_timeout_s:g}s"
                if execution.timed_out
                else f"benchmark 返回码 {execution.return_code}"
            )
            writer.append_failure(
                _failure_payload(
                    model,
                    case,
                    error_type=error_type,
                    error_message=message,
                    return_code=execution.return_code,
                    log_path=log_path,
                    server_alive=server_alive,
                    command=execution.command,
                )
            )
            status.increment_failed()
            if not server_alive:
                raise ServerStartupError("benchmark 期间服务进程退出")
            return None

        parsed = parse_benchmark_result(
            log_path,
            self._structured_paths(
                built.expected_structured_path, paths.raw_result_dir, stem
            ),
        )
        if not parsed.valid:
            message = parsed.error or (
                "缺少必需指标: " + ", ".join(parsed.missing_required)
            )
            writer.append_failure(
                _failure_payload(
                    model,
                    case,
                    error_type="benchmark_parse_failed",
                    error_message=message,
                    return_code=execution.return_code,
                    log_path=log_path,
                    server_alive=server_alive,
                    command=execution.command,
                    extra={
                        "metrics_source": parsed.source,
                        "missing_required": list(parsed.missing_required),
                        "missing_optional": list(parsed.missing_optional),
                    },
                )
            )
            status.increment_failed()
            if not server_alive:
                raise ServerStartupError("解析结果时发现服务进程已退出")
            return None

        writer.append_success(model, case, parsed.metrics)
        status.increment_completed()
        if parsed.missing_optional:
            LOGGER.warning(
                "组合成功但当前 %s 未提供可选指标: %s",
                self.config.framework,
                ", ".join(parsed.missing_optional),
            )
            writer.append_failure(
                _failure_payload(
                    model,
                    case,
                    error_type="optional_metrics_missing",
                    error_message="当前版本未输出部分可选指标",
                    return_code=execution.return_code,
                    log_path=log_path,
                    server_alive=server_alive,
                    command=execution.command,
                    extra={
                        "case_valid": True,
                        "metrics_source": parsed.source,
                        "missing_optional": list(parsed.missing_optional),
                    },
                )
            )
        if not server_alive:
            raise ServerStartupError("benchmark 完成后服务进程已退出")
        return parsed.metrics

    def run_model(
        self,
        model: ModelConfig,
        *,
        resume_manifest: dict[str, Any] | None = None,
        resume_paths: ArtifactPaths | None = None,
    ) -> ModelRunResult:
        issues = validate_runtime(self.config, model)
        _log_issues(issues)
        if _issues_have_errors(issues):
            raise ConfigError(f"模型 {model.display_name} 运行环境检查失败")
        port = self._select_port()
        server_adapter, benchmark_adapter, adapter_errors = self._validate_adapters(
            model, port
        )
        if adapter_errors:
            raise ConfigError("; ".join(adapter_errors))

        if resume_manifest is not None and resume_paths is not None:
            manifest = dict(resume_manifest)
            paths = resume_paths
            manifest["resume_count"] = int(manifest.get("resume_count", 0)) + 1
            manifest["last_resume_time"] = iso_now()
            manifest["actual_port"] = port
            manifest["server_command"] = server_adapter.build_command()
            manifest["server_command_text"] = command_text(manifest["server_command"])
        else:
            paths = self._allocate_paths(model)
            timestamp = paths.timestamp
            paths.create_directories()
            server_log = (
                paths.server_log_dir
                / f"{safe_component(model.display_name)}_{model.parallel_mode}_{timestamp}_server.log"
            )
            server_command = server_adapter.build_command()
            manifest = self._initial_manifest(
                model=model,
                paths=paths,
                port=port,
                server_command=server_command,
                server_log=server_log,
            )
            shutil.copy2(self.config.config_path, paths.config_snapshot_path)

        paths.create_directories()
        server_log = Path(str(manifest["server_log_path"]))
        writer = ResultWriter(paths.csv_path, paths.failures_path)
        all_cases = self.config.cases()
        persisted_skipped_keys = _early_stop_skipped_keys(manifest, all_cases)
        completed_keys = set(writer.completed_keys)
        configured_keys = {case.key for case in all_cases}
        unsupported_completed = completed_keys - configured_keys
        if unsupported_completed:
            raise ConfigError(
                "CSV 包含不在当前测试矩阵中的已完成组合，拒绝恢复: "
                + repr(sorted(unsupported_completed))
            )
        overlap = persisted_skipped_keys & completed_keys
        if overlap:
            raise ConfigError(
                "manifest 的提前停止组合与 CSV 已完成组合重叠，拒绝恢复: "
                + repr(sorted(overlap))
            )
        if not self.config.latency_early_stop.enabled and persisted_skipped_keys:
            raise ConfigError(
                "当前提前停止规则未启用，但 manifest 包含提前停止跳过组合，拒绝恢复"
            )

        derived_skipped_keys: set[tuple[int, int, str, int, int]] = set()
        derived_events: list[
            tuple[
                BenchmarkCase,
                LatencyEarlyStopEvaluation,
                list[BenchmarkCase],
            ]
        ] = []
        if self.config.latency_early_stop.enabled:
            for case_index, completed_case in enumerate(all_cases):
                completed_metrics = writer.completed_metrics(completed_case)
                if completed_metrics is None:
                    continue
                evaluation = evaluate_latency_early_stop(
                    self.config.latency_early_stop,
                    completed_metrics,
                )
                if not evaluation.triggered:
                    continue
                derived_skips = [
                    candidate
                    for candidate in all_cases[case_index + 1 :]
                    if candidate.round_key == completed_case.round_key
                    and candidate.key not in derived_skipped_keys
                    and not writer.is_completed(candidate)
                ]
                if not derived_skips:
                    continue
                derived_skipped_keys.update(
                    candidate.key for candidate in derived_skips
                )
                derived_events.append(
                    (completed_case, evaluation, derived_skips)
                )

        unsupported_skips = persisted_skipped_keys - derived_skipped_keys
        if unsupported_skips:
            raise ConfigError(
                "manifest 包含无法由当前 CSV 成功结果和提前停止规则推导的跳过组合，"
                "拒绝恢复: "
                + repr(sorted(unsupported_skips))
            )

        missing_skipped_keys = derived_skipped_keys - persisted_skipped_keys
        reconstructed_events = [
            _early_stop_event(
                trigger_case,
                evaluation,
                [
                    candidate
                    for candidate in derived_skips
                    if candidate.key in missing_skipped_keys
                ],
                reconstructed_on_resume=True,
            )
            for trigger_case, evaluation, derived_skips in derived_events
            if any(
                candidate.key in missing_skipped_keys
                for candidate in derived_skips
            )
        ]
        skipped_keys = derived_skipped_keys
        manifest["early_stop_skipped_cases"] = [
            configured.to_dict()
            for configured in all_cases
            if configured.key in skipped_keys
        ]
        manifest["skipped_cases"] = len(skipped_keys)
        if reconstructed_events:
            events = manifest.setdefault("early_stop_events", [])
            if not isinstance(events, list):
                raise ConfigError("manifest 的 early_stop_events 必须是列表")
            events.extend(reconstructed_events)
            atomic_write_json(paths.manifest_path, manifest)
            LOGGER.warning(
                "从已落盘 CSV 重建 %s 次延迟提前停止决策，共跳过 %s 个组合",
                len(reconstructed_events),
                len(skipped_keys),
            )
        previous_failed = 0
        previous_start = str(manifest.get("start_time", iso_now()))
        if paths.status_path.is_file():
            try:
                old_status = read_json(paths.status_path)
                previous_failed = int(old_status.get("failed_cases", 0))
                previous_start = str(old_status.get("start_time", previous_start))
            except (ValueError, TypeError):
                pass
        status = StatusStore(
            paths.status_path,
            RunStatus(
                run_id=paths.run_id,
                model=model.display_name,
                stage="validating",
                completed_cases=len(writer.completed_keys),
                failed_cases=previous_failed,
                skipped_cases=len(skipped_keys),
                total_cases=len(all_cases),
                start_time=previous_start,
                message="配置和运行环境检查通过",
            ),
        )
        status.update()
        atomic_write_json(paths.manifest_path, manifest)

        pending_cases = [
            case
            for case in all_cases
            if not writer.is_completed(case) and case.key not in skipped_keys
        ]
        if not pending_cases:
            status.update(
                stage="completed",
                current_case=None,
                message="所有测试组合已完成或已按延迟阈值跳过，无需重复执行",
            )
            manifest.update(
                {
                    "end_time": iso_now(),
                    "successful_cases": len(writer.completed_keys),
                    "failed_cases": previous_failed,
                    "skipped_cases": len(skipped_keys),
                    "final_status": "completed",
                    "error": "",
                }
            )
            atomic_write_json(paths.manifest_path, manifest)
            return ModelRunResult(
                model=model.display_name,
                run_id=paths.run_id,
                final_status="completed",
                csv_path=paths.csv_path,
                completed_cases=len(writer.completed_keys),
                failed_cases=previous_failed,
                skipped_cases=len(skipped_keys),
            )

        process_manager = ProcessManager(paths.pid_path)
        runner = BenchmarkRunner(
            stream_output=self.config.stream_output,
            timeout_s=self.config.request_timeout_s,
        )
        outcome = "failed"
        error_message = ""
        final_stage = "failed"
        try:
            if self.cancel_event.is_set():
                raise RunCancelled("任务在服务启动前被取消")
            status.update(
                stage="starting",
                message=f"正在启动 {self.config.framework} 服务",
            )
            process = process_manager.start(
                server_adapter.build_command(),
                log_path=server_log,
                env=self.config.runtime_environment(),
                cwd=self.config.config_path.parent,
                metadata={
                    "run_id": paths.run_id,
                    "model": model.display_name,
                    "model_path": model.model_path,
                    "host": self.config.server_host,
                    "port": port,
                },
            )
            status.update(
                stage="health_check",
                server_pid=process.pid,
                server_pgid=process.pgid,
                message="轮询健康端点和最小生成请求",
            )
            try:
                server_adapter.wait_until_ready(process, cancel_event=self.cancel_event)
            except InterruptedError as exc:
                raise RunCancelled(str(exc)) from exc
            if self.cancel_event.is_set():
                raise RunCancelled("任务在健康检查期间被取消")
            status.update(stage="warming_up", message="执行独立预热请求")
            warmup_log = paths.server_log_dir / f"{paths.run_id}_warmup.jsonl"
            try:
                server_adapter.warmup(
                    warmup_log, cancel_event=self.cancel_event
                )
            except InterruptedError as exc:
                raise RunCancelled(str(exc)) from exc

            for case_index, case in enumerate(pending_cases):
                if case.key in skipped_keys:
                    continue
                if self.cancel_event.is_set():
                    raise RunCancelled("任务在 benchmark 期间被取消")
                status.update(
                    stage="benchmarking",
                    current_case=case.to_dict(),
                    message="执行测试组合",
                )
                metrics = self._run_benchmark_case(
                    model=model,
                    case=case,
                    paths=paths,
                    adapter=benchmark_adapter,
                    runner=runner,
                    process_manager=process_manager,
                    writer=writer,
                    status=status,
                )
                if metrics is None and self.config.fail_fast:
                    LOGGER.error("FAIL_FAST=true，停止当前模型后续组合")
                    break
                if metrics is None:
                    continue

                evaluation = evaluate_latency_early_stop(
                    self.config.latency_early_stop,
                    metrics,
                )
                if not evaluation.triggered:
                    continue

                remaining_in_round = [
                    candidate
                    for candidate in pending_cases[case_index + 1 :]
                    if candidate.round_key == case.round_key
                    and candidate.key not in skipped_keys
                    and not writer.is_completed(candidate)
                ]
                if not remaining_in_round:
                    LOGGER.info(
                        "延迟阈值在当前轮次最后一个组合达到，无后续并发需要跳过: %s",
                        _early_stop_summary(evaluation),
                    )
                    continue
                skipped_keys.update(candidate.key for candidate in remaining_in_round)
                event = _early_stop_event(
                    case,
                    evaluation,
                    remaining_in_round,
                )
                events = manifest.setdefault("early_stop_events", [])
                if not isinstance(events, list):
                    raise ConfigError("manifest 的 early_stop_events 必须是列表")
                events.append(event)
                manifest["early_stop_skipped_cases"] = [
                    configured.to_dict()
                    for configured in all_cases
                    if configured.key in skipped_keys
                ]
                manifest["skipped_cases"] = len(skipped_keys)
                atomic_write_json(paths.manifest_path, manifest)
                status.increment_skipped(len(remaining_in_round))
                message = (
                    "延迟阈值触发，停止当前并发轮次: "
                    f"{_early_stop_summary(evaluation)}；"
                    f"跳过后续 {len(remaining_in_round)} 个组合，进入下一轮"
                )
                LOGGER.warning(message)
                status.update(message=message)

            outcome = (
                "completed"
                if (
                    status.status.completed_cases + status.status.skipped_cases
                    == status.status.total_cases
                )
                else "completed_with_failures"
            )
            final_stage = "completed"
        except RunCancelled as exc:
            outcome = "cancelled"
            final_stage = "cancelled"
            error_message = str(exc)
            LOGGER.warning("任务已取消: %s", exc)
        except Exception as exc:
            outcome = "failed"
            final_stage = "failed"
            error_message = str(exc)
            LOGGER.exception("模型 %s 运行失败", model.display_name)
        finally:
            try:
                if process_manager.managed is not None:
                    status.update(stage="stopping", message="停止本任务记录的服务进程组")
                    process_manager.stop(self.config.stop_timeout_s)
            except Exception as stop_error:
                LOGGER.exception("停止服务失败")
                outcome = "failed"
                final_stage = "failed"
                suffix = f"服务停止失败: {stop_error}"
                error_message = f"{error_message}; {suffix}" if error_message else suffix
            final_message = {
                "completed": "测试完成",
                "completed_with_failures": "测试完成，部分组合失败",
                "cancelled": "任务被用户取消并已清理服务",
                "failed": "任务失败并已执行清理",
            }[outcome]
            if outcome == "completed" and status.status.skipped_cases:
                final_message += (
                    f"，延迟阈值提前停止共跳过 {status.status.skipped_cases} 个组合"
                )
            status.update(
                stage=final_stage,
                current_case=None,
                server_pid=0,
                server_pgid=0,
                message=final_message + (f": {error_message}" if error_message else ""),
            )
            manifest.update(
                {
                    "end_time": iso_now(),
                    "successful_cases": status.status.completed_cases,
                    "failed_cases": status.status.failed_cases,
                    "skipped_cases": status.status.skipped_cases,
                    "final_status": outcome,
                    "error": error_message,
                    "actual_port": port,
                }
            )
            atomic_write_json(paths.manifest_path, manifest)

        return ModelRunResult(
            model=model.display_name,
            run_id=paths.run_id,
            final_status=outcome,
            csv_path=paths.csv_path,
            completed_cases=status.status.completed_cases,
            failed_cases=status.status.failed_cases,
            skipped_cases=status.status.skipped_cases,
            error=error_message,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="大模型推理性能自动化测试系统"
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.sh")),
        help="统一 Bash 配置文件",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="仅展示命令和测试矩阵")
    mode.add_argument(
        "--validate-only", action="store_true", help="仅执行配置和环境检查"
    )
    parser.add_argument("--model", help="仅运行指定模型 key、显示名或 served name")
    parser.add_argument("--resume", metavar="RUN_ID", help="恢复指定 run_id")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    try:
        config = load_config(args.config)
        orchestrator = Orchestrator(config)
        resume_id = args.resume
        if config.resume and not resume_id and not args.dry_run and not args.validate_only:
            resume_id = orchestrator.find_resume_candidate(args.model)

        if resume_id:
            manifest, resume_model, paths = orchestrator._load_resume(resume_id)
            if args.model and args.model not in {
                resume_model.key,
                resume_model.display_name,
                resume_model.served_model_name,
            }:
                raise ConfigError("--model 与 --resume 指向的模型不一致")
            models = (resume_model,)
        else:
            manifest = None
            paths = None
            models = select_models(config, args.model)

        if args.dry_run:
            orchestrator.dry_run(models)
            return 0
        if args.validate_only:
            return 0 if orchestrator.validate_only(models) else 2

        orchestrator.install_signal_handlers()
        results: list[ModelRunResult] = []
        try:
            for index, model in enumerate(models):
                if orchestrator.cancel_event.is_set():
                    break
                LOGGER.info(
                    "开始模型 %s (%s/%s)", model.display_name, index + 1, len(models)
                )
                result = orchestrator.run_model(
                    model,
                    resume_manifest=manifest if index == 0 else None,
                    resume_paths=paths if index == 0 else None,
                )
                results.append(result)
                LOGGER.info(
                    "模型 %s: status=%s, success=%s, failed=%s, skipped=%s, csv=%s",
                    result.model,
                    result.final_status,
                    result.completed_cases,
                    result.failed_cases,
                    result.skipped_cases,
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
        if any(result.final_status != "completed" for result in results):
            return 1
        return 0
    except ConfigError as exc:
        LOGGER.error("配置错误: %s", exc)
        return 2
    except KeyboardInterrupt:
        LOGGER.warning("用户中断")
        return 130
    except Exception as exc:
        LOGGER.error("未处理错误: %s", exc)
        LOGGER.debug("%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
