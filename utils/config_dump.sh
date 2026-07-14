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
            printf 'A\x1f%s\x1f%s\x1f%s\0' "${name}" "${key}" "${values[${key}]}"
        done
    fi
}

scalar_names=(
    FRAMEWORK GPU_BACKEND GPU_VISIBLE_DEVICES GPU_MEMORY_FRACTION
    PYTORCH_ALLOC_CONF SERVER_HOST CLIENT_HOST PORT AUTO_FIND_PORT
    MAX_MODEL_LEN STARTUP_TIMEOUT_S HEALTH_CHECK_INTERVAL_S
    HEALTH_STABLE_COUNT REQUEST_TIMEOUT_S STOP_TIMEOUT_S WARMUP_REQUESTS
    ENABLE_SPECULATIVE SPECULATIVE_ALGORITHM SPECULATIVE_NUM_STEPS
    SPECULATIVE_EAGLE_TOPK SPECULATIVE_NUM_DRAFT_TOKENS ENABLE_SYMM_MEM
    DISABLE_RADIX_CACHE CUDA_GRAPH_MAX_BS DTYPE QUANTIZATION
    TRUST_REMOTE_CODE CHAT_TEMPLATE BENCHMARK_BACKEND DATASET_NAME
    RANDOM_RANGE_RATIO IGNORE_EOS TOKENIZER_PATH SEED STREAM_OUTPUT
    NUM_PROMPTS_MODE NUM_PROMPTS_FIXED NUM_PROMPTS_MULTIPLIER FAIL_FAST
    RESUME SGLANG_SERVER_COMMAND SGLANG_BENCHMARK_COMMAND
    VLLM_SERVER_COMMAND VLLM_BENCHMARK_COMMAND ARTIFACT_ROOT
)
array_names=(
    MODELS TEST_IO_PAIRS REQUEST_RATES MAX_CONCURRENCIES
    MODEL_DISPLAY_NAMES MODEL_PATHS TOKENIZER_PATHS SERVED_MODEL_NAMES
    MODEL_TP MODEL_PP MODEL_DP MODEL_EP MODEL_REASONING_PARSER
    MODEL_TOOL_CALL_PARSER MODEL_SGLANG_EXTRA_ARGS MODEL_VLLM_EXTRA_ARGS
    MODEL_EXTRA_ARGS ENV_VARS
)

for name in "${scalar_names[@]}"; do
    emit_scalar "${name}"
done
for name in "${array_names[@]}"; do
    emit_array "${name}"
done
