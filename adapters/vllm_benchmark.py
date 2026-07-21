"""vLLM ``bench serve`` capability detection and command construction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from adapters.base import (
    BenchmarkAdapter,
    BenchmarkCommand,
    CapabilityError,
    CliCapabilities,
    option_names,
)
from utils.config import AppConfig, BenchmarkCase, ModelConfig


class VLLMBenchmarkAdapter(BenchmarkAdapter):
    def __init__(self, config: AppConfig, model: ModelConfig, port: int) -> None:
        self.config = config
        self.model = model
        self.port = port
        self.capabilities: CliCapabilities | None = None

    def probe_capabilities(self) -> CliCapabilities:
        self.capabilities = CliCapabilities.probe(
            self.config.vllm_benchmark_command,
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
    ) -> str | None:
        capabilities = self.capabilities
        option = (
            capabilities.resolve(candidates)
            if capabilities is not None
            else candidates[0]
        )
        if option is None:
            if required:
                raise CapabilityError(
                    f"当前 vLLM benchmark CLI 不支持 {description}: "
                    + " / ".join(candidates)
                )
            return None
        command.append(option)
        if value is not None:
            command.append(str(value))
        return option

    def _dataset_and_ratio(self) -> tuple[str, float]:
        dataset = (
            "random"
            if self.config.dataset_name == "random-ids"
            else self.config.dataset_name
        )
        ratio = self.config.random_range_ratio
        if dataset == "random" and math.isclose(ratio, 1.0):
            # SGLang random-ids uses 1.0 for fixed lengths; current vLLM random
            # uses 0.0 for the same fixed-length behavior.
            ratio = 0.0
        if dataset == "random" and not 0.0 <= ratio < 1.0:
            raise CapabilityError(
                "vLLM random dataset 的 random range ratio 必须在 [0, 1)；"
                "SGLang 的 1.0 会自动转换为 vLLM 的 0.0"
            )
        return dataset, ratio

    def build_command(
        self, case: BenchmarkCase, raw_dir: Path, result_stem: str
    ) -> BenchmarkCommand:
        command = list(self.config.vllm_benchmark_command)
        dataset, range_ratio = self._dataset_and_ratio()
        self._add_option(
            command, ("--backend",), self.config.benchmark_backend, description="backend"
        )
        endpoint = (
            "/v1/chat/completions"
            if self.config.benchmark_backend.endswith("chat")
            else "/v1/completions"
        )
        self._add_option(
            command, ("--endpoint",), endpoint, required=False, description="endpoint"
        )
        self._add_option(
            command, ("--model",), self.model.model_path, description="local model path"
        )
        self._add_option(
            command,
            ("--served-model-name",),
            self.model.served_model_name,
            required=False,
            description="served model name",
        )
        self._add_option(
            command,
            ("--tokenizer",),
            self.model.tokenizer_path,
            description="tokenizer",
        )
        self._add_option(command, ("--host",), self.config.client_host, description="host")
        self._add_option(command, ("--port",), self.port, description="port")
        self._add_option(command, ("--dataset-name",), dataset, description="dataset")
        self._add_option(
            command,
            ("--random-range-ratio",),
            range_ratio,
            description="random range ratio",
        )
        self._add_option(
            command,
            ("--random-input-len", "--input-len"),
            case.input_len,
            description="random input length",
        )
        self._add_option(
            command,
            ("--random-output-len", "--output-len"),
            case.output_len,
            description="random output length",
        )
        self._add_option(
            command, ("--num-prompts",), case.num_prompts, description="num prompts"
        )
        self._add_option(
            command,
            ("--max-concurrency",),
            case.max_concurrency,
            description="max concurrency",
        )
        self._add_option(
            command,
            ("--request-rate",),
            case.request_rate,
            description="request rate",
        )
        self._add_option(command, ("--seed",), self.config.seed, description="seed")
        if self.config.ignore_eos:
            self._add_option(command, ("--ignore-eos",), description="ignore EOS")
        if self.config.trust_remote_code or "--trust-remote-code" in option_names(
            self.model.extra_args
        ):
            self._add_option(
                command, ("--trust-remote-code",), description="trust remote code"
            )
        self._add_option(
            command,
            ("--percentile-metrics",),
            "ttft,tpot,itl",
            required=False,
            description="percentile metrics",
        )
        self._add_option(
            command,
            ("--metric-percentiles",),
            "95,99",
            required=False,
            description="metric percentiles",
        )

        expected: Path | None = None
        capabilities = self.capabilities
        can_save = bool(
            capabilities
            and capabilities.available
            and "--save-result" in capabilities.options
            and "--result-filename" in capabilities.options
        )
        if can_save:
            command.append("--save-result")
            filename = f"{result_stem}.json"
            if "--result-dir" in capabilities.options:
                command.extend(("--result-dir", str(raw_dir)))
                command.extend(("--result-filename", filename))
                expected = raw_dir / filename
            else:
                expected = raw_dir / filename
                command.extend(("--result-filename", str(expected)))
        return BenchmarkCommand(tuple(command), expected)
