#!/usr/bin/env bash
# shellcheck shell=bash
# 本文件是服务启动、压测、命名和结果保存的唯一配置来源。

# 每个模型只在这里定义一次配置 key；下面所有关联数组引用同一变量。
MODEL_1="Qwen3.5-35B-A3B"
MODEL_2="Qwen3.5-27B"

# 多模型时继续定义其他 *_KEY，并按期望的测试顺序加入 MODELS。
MODELS=(
    "${MODEL_1}"
    "${MODEL_2}"
)


# key 是配置标识；MODEL_DISPLAY_NAMES 可覆盖最终展示名。
declare -A MODEL_DISPLAY_NAMES=(
    ["${MODEL_1}"]="${MODEL_1}"
    ["${MODEL_2}"]="${MODEL_2}"
)
declare -A MODEL_PATHS=(
    ["${MODEL_1}"]="/data1/${MODEL_1}"
    ["${MODEL_2}"]="/data1/${MODEL_2}"
)
declare -A TOKENIZER_PATHS=(
    ["${MODEL_1}"]="/data1/${MODEL_1}"
    ["${MODEL_2}"]="/data1/${MODEL_2}"
)
declare -A SERVED_MODEL_NAMES=(
    ["${MODEL_1}"]="${MODEL_1}"
    ["${MODEL_2}"]="${MODEL_2}"
)
declare -A MODEL_TP=(
    ["${MODEL_1}"]="4"
    ["${MODEL_2}"]="4"
)
declare -A MODEL_PP=(
    ["${MODEL_1}"]="1"
    ["${MODEL_2}"]="1"
)
declare -A MODEL_DP=(
    ["${MODEL_1}"]="1"
    ["${MODEL_2}"]="1"
)
declare -A MODEL_EP=(
    ["${MODEL_1}"]="1"
    ["${MODEL_2}"]="1"
)
declare -A MODEL_REASONING_PARSER=(
    ["${MODEL_1}"]="qwen3"
    ["${MODEL_2}"]="qwen3"
)
declare -A MODEL_TOOL_CALL_PARSER=(
    ["${MODEL_1}"]="qwen3_coder"
    ["${MODEL_2}"]="qwen3_coder"
)
# 只传给 SGLang 服务的模型额外参数。
declare -A MODEL_SGLANG_EXTRA_ARGS=(
    ["${MODEL_1}"]="--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache"
    ["${MODEL_2}"]="--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache"
)
# 只传给 vLLM 服务的模型额外参数；没有额外参数时保留空字符串。
declare -A MODEL_VLLM_EXTRA_ARGS=(
    ["${MODEL_1}"]=""
    ["${MODEL_2}"]=""
)

# 推理框架：sglang 或 vllm。
FRAMEWORK="sglang"

# GPU 平台由用户显式选择，不做自动识别：
#   cuda  = NVIDIA CUDA
#   rocm  = 海光 DCU / AMD ROCm(HIP)
GPU_BACKEND="cuda"
GPU_VISIBLE_DEVICES="12,13,14,15"
GPU_MEMORY_FRACTION="0.75"
PYTORCH_ALLOC_CONF="expandable_segments:True"

# 传给所选框架服务、benchmark 和两者 --help 能力探测的额外环境变量。
# cuda 模式自动设置 CUDA_VISIBLE_DEVICES；rocm 模式自动同步设置
# HIP_VISIBLE_DEVICES、ROCR_VISIBLE_DEVICES 和 GPU_DEVICE_ORDINAL。
# PyTorch allocator 变量也由 PYTORCH_ALLOC_CONF 统一生成，请勿在此重复。
# 敏感变量会在 manifest 和 dry-run 中脱敏。
declare -A ENV_VARS=(
    # ["HF_ENDPOINT"]="https://hf-mirror.com"
    # ["HF_HOME"]="/data1/huggingface-cache"
    # ["NCCL_DEBUG"]="WARN"
    # ["TOKENIZERS_PARALLELISM"]="false"
)

SERVER_HOST="0.0.0.0"
CLIENT_HOST="127.0.0.1"
PORT="8888"
AUTO_FIND_PORT="false"

MAX_MODEL_LEN=""
STARTUP_TIMEOUT_S="1800"
HEALTH_CHECK_INTERVAL_S="5"
HEALTH_STABLE_COUNT="3"
REQUEST_TIMEOUT_S="3600"
STOP_TIMEOUT_S="30"
WARMUP_REQUESTS="3"

# SGLang 特有选项。FRAMEWORK=vllm 时不会传入；vLLM 特有参数请写入
# MODEL_VLLM_EXTRA_ARGS。
ENABLE_SPECULATIVE="false"
SPECULATIVE_ALGORITHM=""
SPECULATIVE_NUM_STEPS=""
SPECULATIVE_EAGLE_TOPK=""
SPECULATIVE_NUM_DRAFT_TOKENS=""
ENABLE_SYMM_MEM="true"
DISABLE_RADIX_CACHE="true"
CUDA_GRAPH_MAX_BS="24"
DTYPE=""
QUANTIZATION=""
TRUST_REMOTE_CODE="false"
CHAT_TEMPLATE=""

# 留空时按 FRAMEWORK 自动使用 sglang 或 vllm。
BENCHMARK_BACKEND=""
DATASET_NAME="random-ids"
# random-ids 在 vLLM 中会自动映射为 random；当前值 1 在两套框架中
# 都按固定目标长度执行（vLLM 命令会转换为它当前语义下的 0）。
RANDOM_RANGE_RATIO="1"
IGNORE_EOS="false"
TOKENIZER_PATH=""
SEED="42"
STREAM_OUTPUT="true"

TEST_IO_PAIRS=(
    "512:1024"
    "1024:1024"
    "2048:1024"
    "4096:1024"
    "16384:1024"
    "32768:1024"
)
REQUEST_RATES=(
    "inf"
)
MAX_CONCURRENCIES=(
    "1"
    "4"
    "8"
    "16"
    "32"
    "64"
    "96"
    "100"
)
NUM_PROMPTS_MODE="fixed"
NUM_PROMPTS_FIXED="100"
NUM_PROMPTS_MULTIPLIER="5"

FAIL_FAST="false"
RESUME="false"

# 所选框架实际使用对应的两条命令；也可改成容器包装命令。
SGLANG_SERVER_COMMAND="sglang serve"
SGLANG_BENCHMARK_COMMAND=""
VLLM_SERVER_COMMAND="vllm serve"
VLLM_BENCHMARK_COMMAND="vllm bench serve"

# 相对路径以 config.sh 所在目录为基准。
ARTIFACT_ROOT="."
