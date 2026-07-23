#!/usr/bin/env bash

# Reuse the real config helpers, then declare two same-model/same-topology
# experiment variants whose only difference is the complete server argument set.
TEST_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." >/dev/null 2>&1 && pwd)"
# shellcheck disable=SC1091
source "${TEST_ROOT}/config.sh"

add_model_variant \
    "Qwen3.5-27B-experiment-baseline" \
    "Qwen3.5-27B-TP4" \
    "${SGLANG_COMMON_ARGS}" \
    "" \
    "Qwen3.5-27B / experiment baseline"

add_model_variant \
    "Qwen3.5-27B-experiment-tuned" \
    "Qwen3.5-27B-TP4" \
    "${SGLANG_COMMON_ARGS} --dtype bfloat16 --quantization fp8 --disable-radix-cache --cuda-graph-max-bs 16" \
    "" \
    "Qwen3.5-27B / experiment tuned"

# The per-model --dtype above must override this global fallback without
# producing a duplicate CLI option.
DTYPE="float16"
RUNTIME_ID="parameter-case-fixture"
