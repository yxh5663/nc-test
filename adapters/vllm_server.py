"""vLLM server command adapter with shared OpenAI-compatible readiness checks."""

from __future__ import annotations

from typing import Sequence

from adapters.base import (
    CapabilityError,
    CliCapabilities,
    option_names,
    validate_extra_arguments,
)
from adapters.sglang_server import SGLangServerAdapter
from utils.config import AppConfig, ModelConfig


class VLLMServerAdapter(SGLangServerAdapter):
    """Build ``vllm serve`` commands and reuse generic OpenAI health/warmup."""

    def __init__(self, config: AppConfig, model: ModelConfig, port: int) -> None:
        super().__init__(config, model, port)

    def probe_capabilities(self) -> CliCapabilities:
        self.capabilities = CliCapabilities.probe(
            self.config.vllm_server_command,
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
            capabilities.resolve(candidates)
            if capabilities is not None
            else candidates[0]
        )
        if option is None:
            if required:
                raise CapabilityError(
                    f"当前 vLLM 服务 CLI 不支持 {description}: "
                    + " / ".join(candidates)
                )
            return
        command.append(option)
        if value is not None:
            command.append(str(value))

    def build_command(self) -> list[str]:
        command = list(self.config.vllm_server_command)
        extra_options = option_names(self.model.extra_args)
        validate_extra_arguments(self.model.extra_args, self.capabilities)

        # vllm serve uses a positional model tag/path in its stable CLI.
        command.append(self.model.model_path)
        self._add_option(
            command,
            ("--tokenizer",),
            self.model.tokenizer_path,
            description="tokenizer 路径",
        )
        self._add_option(
            command,
            ("--served-model-name",),
            self.model.served_model_name,
            description="served model name",
        )
        self._add_option(
            command,
            ("--tensor-parallel-size", "--tp"),
            self.model.tp,
            description="TP",
        )
        self._add_option(
            command,
            ("--pipeline-parallel-size", "--pp"),
            self.model.pp,
            required=self.model.pp != 1,
            description="PP",
        )
        self._add_option(
            command,
            ("--data-parallel-size", "--dp"),
            self.model.dp,
            required=self.model.dp != 1,
            description="DP",
        )
        if self.model.ep > 1:
            self._add_option(
                command,
                ("--enable-expert-parallel",),
                description="expert parallel",
            )
        self._add_option(
            command, ("--host",), self.config.server_host, description="host"
        )
        self._add_option(command, ("--port",), self.port, description="port")
        if "--gpu-memory-utilization" not in extra_options:
            self._add_option(
                command,
                ("--gpu-memory-utilization",),
                self.config.gpu_memory_fraction,
                description="GPU memory utilization",
            )
        if (
            self.config.max_model_len is not None
            and "--max-model-len" not in extra_options
        ):
            self._add_option(
                command,
                ("--max-model-len",),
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
                ("--enable-auto-tool-choice",),
                description="automatic tool choice",
            )
            self._add_option(
                command,
                ("--tool-call-parser",),
                self.model.tool_call_parser,
                description="tool call parser",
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
        if self.config.enable_speculative:
            raise CapabilityError(
                "ENABLE_SPECULATIVE 是 SGLang 参数组；vLLM 推测解码请关闭该开关，"
                "并通过 MODEL_VLLM_EXTRA_ARGS 配置当前版本的 --speculative-config"
            )

        # Avoid accidental duplication for options automatically emitted above.
        if "--served-model-name" in extra_options:
            raise CapabilityError(
                "MODEL_VLLM_EXTRA_ARGS 不应重复配置 --served-model-name"
            )
        command.extend(self.model.extra_args)
        return command
