#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 1 ]]; then
    printf 'usage: %s CONFIG\n' "$0" >&2
    exit 2
fi

CONFIG_PATH="$1"
# shellcheck disable=SC1090
source "${CONFIG_PATH}"

emit_scalar() {
    local name="$1"
    if [[ -v "${name}" ]]; then
        printf 'S\x1f%s\x1f\x1f%s\0' "${name}" "${!name}"
    fi
}

emit_array() {
    local name="$1"
    if declare -p "${name}" >/dev/null 2>&1; then
        local -n values="${name}"
        local key
        for key in "${!values[@]}"; do
            printf 'A\x1f%s\x1f%s\x1f%s\0' \
                "${name}" "${key}" "${values[${key}]}"
        done
    fi
}

scalar_names=(
    GPU_BACKEND GPU_VISIBLE_DEVICES PYTORCH_ALLOC_CONF
    SERVER_HOST CLIENT_HOST PORT AUTO_FIND_PORT
    STARTUP_TIMEOUT_S HEALTH_CHECK_INTERVAL_S HEALTH_STABLE_COUNT
    READY_LOG_MARKER REQUEST_TIMEOUT_S POLL_INTERVAL_S STOP_TIMEOUT_S
    DATASET_PATH WARMUP_REQUESTS WARMUP_NUM_INFERENCE_STEPS
    NUM_PROMPTS FAIL_FAST RESUME WAN_SERVER_COMMAND ARTIFACT_ROOT
)
array_names=(
    WAN_CASES WAN_WORKLOADS REQUEST_RATES MAX_CONCURRENCIES ENV_VARS
    WAN_CASE_MODEL_DIRS WAN_CASE_MODEL_PATHS WAN_CASE_DISPLAY_NAMES
    WAN_CASE_NUM_GPUS WAN_CASE_SP_DEGREES WAN_CASE_ULYSSES_DEGREES
    WAN_CASE_RING_DEGREES WAN_CASE_CFG_PARALLEL
    WAN_CASE_FSDP_INFERENCE WAN_CASE_SERVER_EXTRA_ARGS
    WAN_WORKLOAD_WIDTHS WAN_WORKLOAD_HEIGHTS WAN_WORKLOAD_NUM_FRAMES
    WAN_WORKLOAD_NUM_INFERENCE_STEPS WAN_WORKLOAD_FPS WAN_WORKLOAD_SEEDS
)

for name in "${scalar_names[@]}"; do
    emit_scalar "${name}"
done
for name in "${array_names[@]}"; do
    emit_array "${name}"
done
