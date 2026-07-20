#!/usr/bin/env bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/config.mock.sh"

PORT="39497"
TEST_IO_PAIRS=("128:32" "256:32")
MAX_CONCURRENCIES=("1" "2" "4")

EARLY_STOP_ENABLED="true"
EARLY_STOP_OPERATOR="${NC_TEST_EARLY_STOP_OPERATOR:-and}"
EARLY_STOP_METRICS="${NC_TEST_EARLY_STOP_METRICS-ttft,tpot,itl}"
EARLY_STOP_MEAN_TTFT_MS="${NC_TEST_EARLY_STOP_MEAN_TTFT_MS-5000}"
EARLY_STOP_MEAN_TPOT_MS="${NC_TEST_EARLY_STOP_MEAN_TPOT_MS-50}"
EARLY_STOP_MEAN_ITL_MS="${NC_TEST_EARLY_STOP_MEAN_ITL_MS-20}"
# Windows cannot reliably preserve an empty environment variable across the
# Python -> Git Bash boundary. Tests use this sentinel to request a true blank.
[[ "${EARLY_STOP_MEAN_TTFT_MS}" == "__EMPTY__" ]] && EARLY_STOP_MEAN_TTFT_MS=""
[[ "${EARLY_STOP_MEAN_TPOT_MS}" == "__EMPTY__" ]] && EARLY_STOP_MEAN_TPOT_MS=""
[[ "${EARLY_STOP_MEAN_ITL_MS}" == "__EMPTY__" ]] && EARLY_STOP_MEAN_ITL_MS=""

ENV_VARS["NC_FAKE_MEAN_TTFT_MS"]="5001"
ENV_VARS["NC_FAKE_MEAN_TPOT_MS"]="51"
ENV_VARS["NC_FAKE_MEAN_ITL_MS"]="21"
