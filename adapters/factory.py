"""Select framework-specific server and benchmark adapters."""

from __future__ import annotations

from typing import TypeAlias

from adapters.sglang_benchmark import SGLangBenchmarkAdapter
from adapters.sglang_server import SGLangServerAdapter
from adapters.vllm_benchmark import VLLMBenchmarkAdapter
from adapters.vllm_server import VLLMServerAdapter
from utils.config import AppConfig, ModelConfig


ServerAdapterType: TypeAlias = SGLangServerAdapter | VLLMServerAdapter
BenchmarkAdapterType: TypeAlias = SGLangBenchmarkAdapter | VLLMBenchmarkAdapter


def create_adapters(
    config: AppConfig, model: ModelConfig, port: int
) -> tuple[ServerAdapterType, BenchmarkAdapterType]:
    if config.framework == "sglang":
        return (
            SGLangServerAdapter(config, model, port),
            SGLangBenchmarkAdapter(config, model, port),
        )
    if config.framework == "vllm":
        return (
            VLLMServerAdapter(config, model, port),
            VLLMBenchmarkAdapter(config, model, port),
        )
    raise ValueError(f"unsupported framework: {config.framework}")

