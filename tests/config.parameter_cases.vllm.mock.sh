#!/usr/bin/env bash

# Exercise the same config-only variant helper with vLLM quoting and
# --option=value syntax.
TEST_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." >/dev/null 2>&1 && pwd)"
# shellcheck disable=SC1091
source "${TEST_ROOT}/config.sh"

FRAMEWORK="vllm"

add_model_variant \
    "Qwen3.5-27B-vllm-speculative" \
    "Qwen3.5-27B-TP4" \
    "" \
    "--dtype=auto --trust-remote-code --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":4}'" \
    "Qwen3.5-27B / vLLM speculative"

# The variant's --dtype=auto must override this global fallback.
DTYPE="float16"
RUNTIME_ID="vllm-parameter-case-fixture"
