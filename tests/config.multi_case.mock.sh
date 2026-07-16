#!/usr/bin/env bash

# 两个测试配置共享同一个模型目录和 API served name，仅并行参数不同。
MODELS=("shared-tp4" "shared-tp8")
declare -A MODEL_DISPLAY_NAMES=(
    ["shared-tp4"]="Shared Model TP4"
    ["shared-tp8"]="Shared Model TP8"
)
declare -A MODEL_PATHS=(
    ["shared-tp4"]="."
    ["shared-tp8"]="."
)
declare -A TOKENIZER_PATHS=(
    ["shared-tp4"]="."
    ["shared-tp8"]="."
)
declare -A SERVED_MODEL_NAMES=(
    ["shared-tp4"]="shared-model"
    ["shared-tp8"]="shared-model"
)
declare -A MODEL_TP=(
    ["shared-tp4"]="4"
    ["shared-tp8"]="8"
)
declare -A MODEL_PP=(["shared-tp4"]="1" ["shared-tp8"]="1")
declare -A MODEL_DP=(["shared-tp4"]="1" ["shared-tp8"]="1")
declare -A MODEL_EP=(["shared-tp4"]="1" ["shared-tp8"]="1")
declare -A MODEL_REASONING_PARSER=(["shared-tp4"]="" ["shared-tp8"]="")
declare -A MODEL_TOOL_CALL_PARSER=(["shared-tp4"]="" ["shared-tp8"]="")
declare -A MODEL_SGLANG_EXTRA_ARGS=(["shared-tp4"]="" ["shared-tp8"]="")
declare -A MODEL_VLLM_EXTRA_ARGS=(["shared-tp4"]="" ["shared-tp8"]="")

FRAMEWORK="sglang"
GPU_BACKEND="cpu"
GPU_VISIBLE_DEVICES=""
GPU_MEMORY_FRACTION="0.5"
SERVER_HOST="127.0.0.1"
CLIENT_HOST="127.0.0.1"
PORT="39493"
AUTO_FIND_PORT="true"
TEST_IO_PAIRS=("128:32")
REQUEST_RATES=("1")
MAX_CONCURRENCIES=("1")
NUM_PROMPTS_MODE="fixed"
NUM_PROMPTS_FIXED="2"
SGLANG_SERVER_COMMAND="sglang serve"
SGLANG_BENCHMARK_COMMAND="python -m sglang.benchmark.serving"
ARTIFACT_ROOT=".artifacts-multi-case"
