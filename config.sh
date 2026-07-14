#!/usr/bin/env bash
# shellcheck shell=bash
# 本文件是服务启动、压测、命名和结果保存的唯一配置来源。

# 每个模型只在这里定义一次配置 key；下面所有关联数组引用同一变量。
QWEN35_FP8_KEY="Qwen3.5-35B-A3B"
QWEN35_27B_KEY="Qwen3.5-27B"

# 多模型时继续定义其他 *_KEY，并按期望的测试顺序加入 MODELS。
MODELS=(
    "${QWEN35_FP8_KEY}"
    "${QWEN35_27B_KEY}"
)

# key 是配置标识；MODEL_DISPLAY_NAMES 可覆盖最终展示名。
declare -A MODEL_DISPLAY_NAMES=(
    ["${QWEN35_FP8_KEY}"]="${QWEN35_FP8_KEY}"
    ["${QWEN35_27B_KEY}"]="${QWEN35_27B_KEY}"
)
declare -A MODEL_PATHS=(
    ["${QWEN35_FP8_KEY}"]="/data1/${QWEN35_FP8_KEY}"
    ["${QWEN35_27B_KEY}"]="/data1/${QWEN35_27B_KEY}"
)
declare -A TOKENIZER_PATHS=(
    ["${QWEN35_FP8_KEY}"]="/data1/${QWEN35_FP8_KEY}"
    ["${QWEN35_27B_KEY}"]="/data1/${QWEN35_27B_KEY}"
)
declare -A SERVED_MODEL_NAMES=(
    ["${QWEN35_FP8_KEY}"]="${QWEN35_FP8_KEY}"
    ["${QWEN35_27B_KEY}"]="${QWEN35_27B_KEY}"
)
declare -A MODEL_TP=(
    ["${QWEN35_FP8_KEY}"]="4"
    ["${QWEN35_27B_KEY}"]="4"
)
declare -A MODEL_PP=(
    ["${QWEN35_FP8_KEY}"]="1"
    ["${QWEN35_27B_KEY}"]="1"
)
declare -A MODEL_DP=(
    ["${QWEN35_FP8_KEY}"]="1"
    ["${QWEN35_27B_KEY}"]="1"
)
declare -A MODEL_EP=(
    ["${QWEN35_FP8_KEY}"]="1"
    ["${QWEN35_27B_KEY}"]="1"
)
declare -A MODEL_REASONING_PARSER=(
    ["${QWEN35_FP8_KEY}"]="qwen3"
    ["${QWEN35_27B_KEY}"]="qwen3"
)
declare -A MODEL_TOOL_CALL_PARSER=(
    ["${QWEN35_FP8_KEY}"]="qwen3_coder"
    ["${QWEN35_27B_KEY}"]="qwen3_coder"
)
declare -A MODEL_EXTRA_ARGS=(
    ["${QWEN35_FP8_KEY}"]="--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache"
    ["${QWEN35_27B_KEY}"]="--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache"
)

FRAMEWORK="sglang"

GPU_BACKEND="cuda"
GPU_VISIBLE_DEVICES="12,13,14,15"
GPU_MEMORY_FRACTION="0.75"
PYTORCH_ALLOC_CONF="expandable_segments:True"

# 传给 SGLang 服务、benchmark 和两者 --help 能力探测的额外环境变量。
# CUDA/HIP 可见设备及 PyTorch allocator 请继续使用上面的专用配置，
# 不要在此重复定义。敏感变量会在 manifest 和 dry-run 中脱敏。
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

# 模型特有选项。适配器只在值有效且当前 CLI 支持时传入。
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

BENCHMARK_BACKEND="sglang"
DATASET_NAME="random-ids"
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

# 留空时分别使用 `sglang serve` 和当前 Python 的 sglang.benchmark.serving。
# 这两个入口也便于适配容器包装命令及执行模拟集成测试。
SGLANG_SERVER_COMMAND="sglang serve"
SGLANG_BENCHMARK_COMMAND=""

# 相对路径以 config.sh 所在目录为基准。
ARTIFACT_ROOT="."
