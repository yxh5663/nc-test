#!/usr/bin/env bash
# shellcheck shell=bash
# 本文件是服务启动、压测、命名和结果保存的唯一配置来源。

# 模型默认位于 MODEL_ROOT/<模型目录名>。如果某个模型不遵循此规则，可在
# add_model/add_model_case 末尾使用可选参数单独覆盖路径和名称。
MODEL_ROOT="/data1"

# add_model 适合每个模型只测一组参数，参数顺序：
#   模型目录名 TP PP DP EP reasoning_parser tool_call_parser SGLang额外参数 vLLM额外参数
#   可选参数（第 10～13 个）：模型路径 tokenizer路径 served_name 展示名。
#
# add_model_case 用于同一个模型测试多组参数，参数顺序：
#   测试配置名 模型目录名 TP PP DP EP reasoning_parser tool_call_parser
#   SGLang额外参数 vLLM额外参数
#   可选参数（第 11～14 个）：模型路径 tokenizer路径 served_name 展示名。
# 测试配置名必须唯一；模型目录名可以重复。下方关联数组会自动生成。
MODELS=()
declare -A MODEL_DISPLAY_NAMES=()
declare -A MODEL_PATHS=()
declare -A TOKENIZER_PATHS=()
declare -A SERVED_MODEL_NAMES=()
declare -A MODEL_TP=()
declare -A MODEL_PP=()
declare -A MODEL_DP=()
declare -A MODEL_EP=()
declare -A MODEL_REASONING_PARSER=()
declare -A MODEL_TOOL_CALL_PARSER=()
declare -A MODEL_SGLANG_EXTRA_ARGS=()
declare -A MODEL_VLLM_EXTRA_ARGS=()

add_model_case() {
    if (( $# < 10 || $# > 14 )); then
        printf 'add_model_case 需要 10 个必填参数和最多 4 个可选参数，当前收到 %s 个\n' "$#" >&2
        return 2
    fi

    local key="$1"
    local model_name="$2"
    if [[ -z "${key}" ]]; then
        printf 'add_model_case 的测试配置名不能为空\n' >&2
        return 2
    fi
    if [[ -z "${model_name}" ]]; then
        printf 'add_model_case 的模型目录名不能为空\n' >&2
        return 2
    fi

    local existing_key
    for existing_key in "${MODELS[@]}"; do
        if [[ "${existing_key}" == "${key}" ]]; then
            printf 'add_model_case 的测试配置名不能重复：%s\n' "${key}" >&2
            return 2
        fi
    done

    local model_path="${11:-${MODEL_ROOT%/}/${model_name}}"
    local tokenizer_path="${12:-${model_path}}"
    local served_name="${13:-${model_name}}"
    local display_name="${14:-${key}}"

    MODELS+=("${key}")
    MODEL_DISPLAY_NAMES["${key}"]="${display_name}"
    MODEL_PATHS["${key}"]="${model_path}"
    TOKENIZER_PATHS["${key}"]="${tokenizer_path}"
    SERVED_MODEL_NAMES["${key}"]="${served_name}"
    MODEL_TP["${key}"]="$3"
    MODEL_PP["${key}"]="$4"
    MODEL_DP["${key}"]="$5"
    MODEL_EP["${key}"]="$6"
    MODEL_REASONING_PARSER["${key}"]="$7"
    MODEL_TOOL_CALL_PARSER["${key}"]="$8"
    MODEL_SGLANG_EXTRA_ARGS["${key}"]="$9"
    MODEL_VLLM_EXTRA_ARGS["${key}"]="${10}"
}

add_model() {
    if (( $# < 9 || $# > 13 )); then
        printf 'add_model 需要 9 个必填参数和最多 4 个可选参数，当前收到 %s 个\n' "$#" >&2
        return 2
    fi

    local model_name="$1"
    add_model_case "${model_name}" "${model_name}" "${@:2}"
}

# 每个模型只测一组参数时继续使用 add_model。
add_model "Qwen3.5-35B-A3B" \
            "4" "1" "1" "1" \
            "qwen3" "qwen3_coder" \
            "--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache" \
            ""
add_model "Qwen3.5-27B" \
            "4" "1" "1" "1" \
            "qwen3" "qwen3_coder" \
            "--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache" \
            ""
# 同一个模型测试多组参数时使用 add_model_case；第一列是唯一测试配置名，
# 第二列才是 MODEL_ROOT 下的真实模型目录名。下面示例按需取消注释，并确保
# GPU_VISIBLE_DEVICES 至少包含 8 张卡。
# add_model_case "Qwen3.5-27B-TP4" "Qwen3.5-27B" "4" "1" "1" "1" "qwen3" "qwen3_coder" "--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache" ""
# add_model_case "Qwen3.5-27B-TP8" "Qwen3.5-27B" "8" "1" "1" "1" "qwen3" "qwen3_coder" "--mamba-scheduler-strategy extra_buffer --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache" ""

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

# 按 mean 延迟阈值提前结束当前并发轮次，默认关闭。
# 一轮是同一个 input/output/request_rate 下按 MAX_CONCURRENCIES 顺序执行的测试；
# 触发后保留当前结果、跳过本轮后续并发，并继续下一轮。
EARLY_STOP_ENABLED="false"
# 多个所选指标使用 and（全部超过）或 or（任意一个超过）连接。
EARLY_STOP_OPERATOR="and"
# 标量字符串，使用逗号或空格分隔；只允许 ttft、tpot、itl，且不能重复。
EARLY_STOP_METRICS="ttft,tpot,itl"
# 阈值单位均为毫秒；启用时，所选指标的阈值必须是有限正数。
EARLY_STOP_MEAN_TTFT_MS="5000"
EARLY_STOP_MEAN_TPOT_MS="50"
EARLY_STOP_MEAN_ITL_MS="20"

FAIL_FAST="false"
RESUME="false"

# 所选框架实际使用对应的两条命令；也可改成容器包装命令。
SGLANG_SERVER_COMMAND="sglang serve"
SGLANG_BENCHMARK_COMMAND=""
VLLM_SERVER_COMMAND="vllm serve"
VLLM_BENCHMARK_COMMAND="vllm bench serve"

# 相对路径以 config.sh 所在目录为基准。
ARTIFACT_ROOT="."
