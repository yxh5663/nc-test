"""SGLang benchmark CLI capability detection and command construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from adapters.base import BenchmarkAdapter, CapabilityError, CliCapabilities
from utils.config import AppConfig, BenchmarkCase, ModelConfig


@dataclass(frozen=True)
class BenchmarkCommand:
    command: tuple[str, ...]
    expected_structured_path: Path | None


class SGLangBenchmarkAdapter(BenchmarkAdapter):
    def __init__(self, config: AppConfig, model: ModelConfig, port: int) -> None:
        self.config = config
        self.model = model
        self.port = port
        self.capabilities: CliCapabilities | None = None

    def probe_capabilities(self) -> CliCapabilities:
        self.capabilities = CliCapabilities.probe(
            self.config.sglang_benchmark_command,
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
            capabilities.resolve(candidates) if capabilities is not None else candidates[0]
        )
        if option is None:
            if required:
                raise CapabilityError(
                    f"当前 SGLang benchmark CLI 不支持 {description}: "
                    + " / ".join(candidates)
                )
            return None
        command.append(option)
        if value is not None:
            command.append(str(value))
        return option

    def build_command(
        self, case: BenchmarkCase, raw_dir: Path, result_stem: str
    ) -> BenchmarkCommand:
        command = list(self.config.sglang_benchmark_command)
        self._add_option(
            command, ("--backend",), self.config.benchmark_backend, description="backend"
        )
        self._add_option(
            command,
            ("--model",),
            self.model.model_path,
            description="local model path",
        )
        # Newer SGLang versions distinguish the local model/tokenizer source from
        # the model ID sent to the serving endpoint.  Keeping these values
        # separate prevents AutoTokenizer's chat-template precheck from treating a
        # short served name as a Hugging Face repository and retrying the network.
        # Older CLIs do not expose this option; the native sglang backend does not
        # put the model name in /generate requests, so omitting it is compatible.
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
        self._add_option(
            command,
            ("--dataset-name",),
            self.config.dataset_name,
            description="dataset name",
        )
        self._add_option(
            command,
            ("--random-range-ratio",),
            self.config.random_range_ratio,
            description="random range ratio",
        )
        self._add_option(
            command,
            ("--random-input-len",),
            case.input_len,
            description="random input length",
        )
        self._add_option(
            command,
            ("--random-output-len",),
            case.output_len,
            description="random output length",
        )
        self._add_option(
            command,
            ("--num-prompts",),
            case.num_prompts,
            description="num prompts",
        )
        self._add_option(
            command,
            ("--max-concurrency",),
            case.max_concurrency,
            description="max concurrency",
        )
        self._add_option(
            command,
            ("--request-rate", "--request_rate"),
            case.request_rate,
            description="request rate",
        )
        self._add_option(command, ("--seed",), self.config.seed, description="seed")
        if not self.config.ignore_eos:
            self._add_option(
                command,
                ("--disable-ignore-eos",),
                description="允许 EOS 提前结束",
            )
        else:
            # Most versions ignore EOS by default. If a positive option exists, use it;
            # otherwise absence of --disable-ignore-eos already has the configured meaning.
            self._add_option(
                command,
                ("--ignore-eos",),
                required=False,
                description="ignore EOS",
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
