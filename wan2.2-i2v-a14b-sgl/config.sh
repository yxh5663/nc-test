#!/usr/bin/env bash
# shellcheck shell=bash
# WAN I2V 测试的唯一配置入口。模型默认位于 MODEL_ROOT/<MODEL_DIR>。

MODEL_ROOT="/data1"

# add_wan_case 参数：
#   CASE_KEY MODEL_DIR NUM_GPUS SP_DEGREE ULYSSES_DEGREE RING_DEGREE
#   CFG_PARALLEL FSDP_INFERENCE SERVER_EXTRA_ARGS
#   [MODEL_PATH] [DISPLAY_NAME]
# CASE_KEY 必须唯一；同一个 MODEL_DIR 可以用不同 CASE_KEY 配置多组卡数。
WAN_CASES=()
declare -A WAN_CASE_MODEL_DIRS=()
declare -A WAN_CASE_MODEL_PATHS=()
declare -A WAN_CASE_DISPLAY_NAMES=()
declare -A WAN_CASE_NUM_GPUS=()
declare -A WAN_CASE_SP_DEGREES=()
declare -A WAN_CASE_ULYSSES_DEGREES=()
declare -A WAN_CASE_RING_DEGREES=()
declare -A WAN_CASE_CFG_PARALLEL=()
declare -A WAN_CASE_FSDP_INFERENCE=()
declare -A WAN_CASE_SERVER_EXTRA_ARGS=()

add_wan_case() {
    if (( $# < 9 || $# > 11 )); then
        printf 'add_wan_case 需要 9 个必填参数和最多 2 个可选参数，当前收到 %s 个\n' "$#" >&2
        return 2
    fi

    local key="$1"
    local model_dir="$2"
    if [[ -z "${key}" || -z "${model_dir}" ]]; then
        printf 'add_wan_case 的 CASE_KEY 和 MODEL_DIR 不能为空\n' >&2
        return 2
    fi

    local existing
    for existing in "${WAN_CASES[@]}"; do
        if [[ "${existing}" == "${key}" ]]; then
            printf 'add_wan_case 的 CASE_KEY 不能重复：%s\n' "${key}" >&2
            return 2
        fi
    done

    local model_path="${10:-${MODEL_ROOT%/}/${model_dir}}"
    local display_name="${11:-${key}}"
    WAN_CASES+=("${key}")
    WAN_CASE_MODEL_DIRS["${key}"]="${model_dir}"
    WAN_CASE_MODEL_PATHS["${key}"]="${model_path}"
    WAN_CASE_DISPLAY_NAMES["${key}"]="${display_name}"
    WAN_CASE_NUM_GPUS["${key}"]="$3"
    WAN_CASE_SP_DEGREES["${key}"]="$4"
    WAN_CASE_ULYSSES_DEGREES["${key}"]="$5"
    WAN_CASE_RING_DEGREES["${key}"]="$6"
    WAN_CASE_CFG_PARALLEL["${key}"]="$7"
    WAN_CASE_FSDP_INFERENCE["${key}"]="$8"
    WAN_CASE_SERVER_EXTRA_ARGS["${key}"]="$9"
}

# add_wan_workload 参数：
#   WORKLOAD_KEY WIDTH HEIGHT NUM_FRAMES NUM_INFERENCE_STEPS FPS SEED
WAN_WORKLOADS=()
declare -A WAN_WORKLOAD_WIDTHS=()
declare -A WAN_WORKLOAD_HEIGHTS=()
declare -A WAN_WORKLOAD_NUM_FRAMES=()
declare -A WAN_WORKLOAD_NUM_INFERENCE_STEPS=()
declare -A WAN_WORKLOAD_FPS=()
declare -A WAN_WORKLOAD_SEEDS=()

add_wan_workload() {
    if (( $# != 7 )); then
        printf 'add_wan_workload 需要 7 个参数，当前收到 %s 个\n' "$#" >&2
        return 2
    fi

    local key="$1"
    if [[ -z "${key}" ]]; then
        printf 'add_wan_workload 的 WORKLOAD_KEY 不能为空\n' >&2
        return 2
    fi

    local existing
    for existing in "${WAN_WORKLOADS[@]}"; do
        if [[ "${existing}" == "${key}" ]]; then
            printf 'add_wan_workload 的 WORKLOAD_KEY 不能重复：%s\n' "${key}" >&2
            return 2
        fi
    done

    WAN_WORKLOADS+=("${key}")
    WAN_WORKLOAD_WIDTHS["${key}"]="$2"
    WAN_WORKLOAD_HEIGHTS["${key}"]="$3"
    WAN_WORKLOAD_NUM_FRAMES["${key}"]="$4"
    WAN_WORKLOAD_NUM_INFERENCE_STEPS["${key}"]="$5"
    WAN_WORKLOAD_FPS["${key}"]="$6"
    WAN_WORKLOAD_SEEDS["${key}"]="$7"
}

# 当前默认部署：16 卡 = 8 路序列并行 × 2 路 CFG 并行。
add_wan_case \
    "Wan2.2-I2V-A14B-16GPU" "Wan2.2-I2V-A14B-Diffusers" \
    "16" "8" "8" "1" \
    "true" "true" \
    "--performance-mode manual --dit-layerwise-offload false --dit-cpu-offload false --text-encoder-cpu-offload true --image-encoder-cpu-offload false --vae-cpu-offload false"

# 同一模型需要测 4/8/16 卡时，可继续增加唯一 CASE_KEY；任务按顺序运行。
# add_wan_case "Wan2.2-I2V-A14B-8GPU" "Wan2.2-I2V-A14B-Diffusers" "8" "4" "4" "1" "true" "true" "--performance-mode manual"
# add_wan_case "Wan2.2-I2V-A14B-4GPU" "Wan2.2-I2V-A14B-Diffusers" "4" "2" "2" "1" "true" "true" "--performance-mode manual"

add_wan_workload "720p-81f-35step" "1280" "720" "81" "35" "16" "42"

# GPU 平台由用户显式选择，不自动识别：cuda 或 rocm。
GPU_BACKEND="cuda"
GPU_VISIBLE_DEVICES="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
PYTORCH_ALLOC_CONF="expandable_segments:True"

# 额外环境变量会传给服务和客户端。GPU 可见性变量由上面的统一配置生成。
declare -A ENV_VARS=(
    ["SGLANG_USE_RUNAI_MODEL_STREAMER"]="false"
    ["RUNAI_STREAMER_DIST"]="0"
)

SERVER_HOST="0.0.0.0"
CLIENT_HOST="127.0.0.1"
PORT="30000"
AUTO_FIND_PORT="true"

STARTUP_TIMEOUT_S="3600"
HEALTH_CHECK_INTERVAL_S="5"
HEALTH_STABLE_COUNT="3"
READY_LOG_MARKER="The server is fired up and ready to roll!"
REQUEST_TIMEOUT_S="7200"
POLL_INTERVAL_S="2"
STOP_TIMEOUT_S="30"

DATASET_PATH="/data/i2v_images"
WARMUP_REQUESTS="1"
WARMUP_NUM_INFERENCE_STEPS="1"
NUM_PROMPTS="4"
REQUEST_RATES=("inf")
MAX_CONCURRENCIES=("4")

FAIL_FAST="false"
RESUME="false"
WAN_SERVER_COMMAND="sglang serve"

# 相对路径以本 config.sh 所在目录为基准。
ARTIFACT_ROOT="."
