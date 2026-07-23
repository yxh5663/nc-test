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

# 基于已经声明的测试配置创建参数实验变体。新变体复制模型路径、tokenizer、
# served name、并行度和 parser，但完整替换两套框架的 extra args，便于在同一
# 模型上真正增加或删除某个参数，而不是把参数继续追加到基准组。
# 参数顺序：
#   新测试配置名 基础测试配置名 完整SGLang参数 完整vLLM参数 [展示名]
add_model_variant() {
    if (( $# < 4 || $# > 5 )); then
        printf 'add_model_variant 需要 4 个必填参数和 1 个可选展示名，当前收到 %s 个\n' "$#" >&2
        return 2
    fi

    local key="$1"
    local base_key="$2"
    local base_exists="false"
    local existing_key
    for existing_key in "${MODELS[@]}"; do
        if [[ "${existing_key}" == "${base_key}" ]]; then
            base_exists="true"
            break
        fi
    done
    if [[ "${base_exists}" != "true" ]]; then
        printf 'add_model_variant 的基础测试配置不存在：%s\n' "${base_key}" >&2
        return 2
    fi

    local display_name="${5:-${key}}"
    add_model_case \
        "${key}" \
        "${SERVED_MODEL_NAMES[${base_key}]}" \
        "${MODEL_TP[${base_key}]}" \
        "${MODEL_PP[${base_key}]}" \
        "${MODEL_DP[${base_key}]}" \
        "${MODEL_EP[${base_key}]}" \
        "${MODEL_REASONING_PARSER[${base_key}]}" \
        "${MODEL_TOOL_CALL_PARSER[${base_key}]}" \
        "$3" "$4" \
        "${MODEL_PATHS[${base_key}]}" \
        "${TOKENIZER_PATHS[${base_key}]}" \
        "${SERVED_MODEL_NAMES[${base_key}]}" \
        "${display_name}"
}

# 每个模型只测一组参数时继续使用 add_model。把所有实验组都需要的参数放在
# COMMON 中，把待比较参数放在每个 case/variant 自己的完整参数字符串中。
SGLANG_COMMON_ARGS="--mamba-scheduler-strategy extra_buffer"
SGLANG_CURRENT_ARGS="${SGLANG_COMMON_ARGS} --enable-symm-mem --cuda-graph-max-bs 24 --disable-radix-cache"

# add_model "Qwen3.5-35B-A3B" \
#             "4" "1" "1" "1" \
#             "qwen3" "qwen3_coder" \
#             "${SGLANG_CURRENT_ARGS}" \
#             ""
# add_model "Qwen3.5-27B" \
#             "4" "1" "1" "1" \
#             "qwen3" "qwen3_coder" \
#             "${SGLANG_CURRENT_ARGS}" \
#             ""

add_model_case \
    "Qwen3.5-27B-TP4" \
    "Qwen3.5-27B" \
    "4" "1" "1" "1" \
    "qwen3" "qwen3_coder" \
    "${SGLANG_CURRENT_ARGS}" \
    ""

# mtp
add_model_case \
    "Qwen3.5-27B-TP4-MTP" \
    "Qwen3.5-27B" \
    "4" "1" "1" "1" \
    "qwen3" "qwen3_coder" \
    "${SGLANG_CURRENT_ARGS} --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4" \
    ""

# 参数对比示例：取消注释后会复用 Qwen3.5-27B-TP4 的模型/并行配置并顺序运行。
# 每个 variant 的第三、第四个参数都是该框架的“完整参数”，不是增量追加。
# add_model_variant "Qwen3.5-27B-baseline" "Qwen3.5-27B-TP4" "${SGLANG_COMMON_ARGS}" ""
# add_model_variant "Qwen3.5-27B-symm" "Qwen3.5-27B-TP4" "${SGLANG_COMMON_ARGS} --enable-symm-mem" ""
# add_model_variant "Qwen3.5-27B-no-radix" "Qwen3.5-27B-TP4" "${SGLANG_COMMON_ARGS} --disable-radix-cache" ""
# add_model_variant "Qwen3.5-27B-cg24" "Qwen3.5-27B-TP4" "${SGLANG_COMMON_ARGS} --cuda-graph-max-bs 24" ""
# add_model_variant "Qwen3.5-27B-fp8" "Qwen3.5-27B-TP4" "${SGLANG_COMMON_ARGS} --dtype bfloat16 --quantization fp8" ""
# add_model_variant "Qwen3.5-27B-eagle" "Qwen3.5-27B-TP4" "${SGLANG_COMMON_ARGS} --speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 8 --speculative-num-draft-tokens 16" ""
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

# 推理环境的稳定标识。直接使用当前 Python 环境中的框架时可留空，manifest
# 会自动记录 Python/框架/PyTorch/驱动/GPU 信息；如果命令指向外部 venv、
# 容器包装器或不同镜像，必须填写版本号或镜像 digest，才能可靠阻止错误 resume。
RUNTIME_ID=""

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
# 做逐 case 参数对比时，以下自动注入项建议保持中性，并在每个
# MODEL_*_EXTRA_ARGS / add_model_variant 中显式写出。当前默认模型已在各自
# SGLang extra args 中包含原有值，因此这里中性化不会改变实际启动命令。
ENABLE_SYMM_MEM="false"
DISABLE_RADIX_CACHE="false"
CUDA_GRAPH_MAX_BS=""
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
