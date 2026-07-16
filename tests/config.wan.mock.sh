#!/usr/bin/env bash
# Minimal WAN configuration used by unit and lifecycle integration tests.

WAN_CASES=("wan-mock")
declare -A WAN_CASE_MODEL_DIRS=(["wan-mock"]="shared-wan-model")
declare -A WAN_CASE_MODEL_PATHS=(["wan-mock"]="${WAN_TEST_MODEL_PATH:?}")
declare -A WAN_CASE_DISPLAY_NAMES=(["wan-mock"]="WAN Mock")
declare -A WAN_CASE_NUM_GPUS=(["wan-mock"]="1")
declare -A WAN_CASE_SP_DEGREES=(["wan-mock"]="1")
declare -A WAN_CASE_ULYSSES_DEGREES=(["wan-mock"]="1")
declare -A WAN_CASE_RING_DEGREES=(["wan-mock"]="1")
declare -A WAN_CASE_CFG_PARALLEL=(["wan-mock"]="false")
declare -A WAN_CASE_FSDP_INFERENCE=(["wan-mock"]="false")
declare -A WAN_CASE_SERVER_EXTRA_ARGS=(["wan-mock"]="")

WAN_WORKLOADS=("mock-1280x720")
declare -A WAN_WORKLOAD_WIDTHS=(["mock-1280x720"]="1280")
declare -A WAN_WORKLOAD_HEIGHTS=(["mock-1280x720"]="720")
declare -A WAN_WORKLOAD_NUM_FRAMES=(["mock-1280x720"]="81")
declare -A WAN_WORKLOAD_NUM_INFERENCE_STEPS=(["mock-1280x720"]="35")
declare -A WAN_WORKLOAD_FPS=(["mock-1280x720"]="16")
declare -A WAN_WORKLOAD_SEEDS=(["mock-1280x720"]="42")

GPU_BACKEND="cuda"
GPU_VISIBLE_DEVICES="0"
PYTORCH_ALLOC_CONF="expandable_segments:True"
declare -A ENV_VARS=(
    ["FAKE_WAN_CAPTURE_PATH"]="${WAN_TEST_CAPTURE_PATH:?}"
    ["FAKE_WAN_READY_DELAY"]="0.1"
)

SERVER_HOST="127.0.0.1"
CLIENT_HOST="127.0.0.1"
PORT="${WAN_TEST_PORT:?}"
AUTO_FIND_PORT="false"
STARTUP_TIMEOUT_S="10"
HEALTH_CHECK_INTERVAL_S="0.05"
HEALTH_STABLE_COUNT="1"
READY_LOG_MARKER="The server is fired up and ready to roll!"
REQUEST_TIMEOUT_S="10"
POLL_INTERVAL_S="0.02"
STOP_TIMEOUT_S="2"

DATASET_PATH="${WAN_TEST_DATASET_PATH:?}"
WARMUP_REQUESTS="1"
WARMUP_NUM_INFERENCE_STEPS="1"
NUM_PROMPTS="2"
REQUEST_RATES=("inf")
MAX_CONCURRENCIES=("2")
FAIL_FAST="false"
RESUME="false"
WAN_SERVER_COMMAND="${WAN_TEST_COMMAND:?}"
ARTIFACT_ROOT="${WAN_TEST_ARTIFACT_ROOT:?}"
