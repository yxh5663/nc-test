#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

# 正式任务默认通过 nohup 后台运行，避免 SSH 断开导致主控退出。
# dry-run、配置检查和帮助保持前台；--foreground 可用于调试真实任务。
RUN_FOREGROUND="false"
PYTHON_ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --foreground)
            RUN_FOREGROUND="true"
            ;;
        --dry-run|--validate-only|--help|-h)
            RUN_FOREGROUND="true"
            PYTHON_ARGS+=("${arg}")
            ;;
        *)
            PYTHON_ARGS+=("${arg}")
            ;;
    esac
done

if [[ "${RUN_FOREGROUND}" == "true" ]]; then
    exec "${PYTHON_BIN}" "${SCRIPT_DIR}/orchestrator.py" \
        --config "${SCRIPT_DIR}/config.sh" "${PYTHON_ARGS[@]}"
fi

ORCHESTRATOR_LOG_DIR="${SCRIPT_DIR}/logs/orchestrator"
LAUNCHER_PID_DIR="${SCRIPT_DIR}/runtime/launcher"
mkdir -p "${ORCHESTRATOR_LOG_DIR}" "${LAUNCHER_PID_DIR}"

LAUNCH_TIME="$(date '+%Y-%m-%d-%H-%M-%S')"
LAUNCH_ID="${LAUNCH_TIME}_shell${$}"
ORCHESTRATOR_LOG="${ORCHESTRATOR_LOG_DIR}/orchestrator_${LAUNCH_ID}.log"
LAUNCHER_PID_FILE="${LAUNCHER_PID_DIR}/orchestrator_${LAUNCH_ID}.pid"

export PYTHONUNBUFFERED="1"
nohup "${PYTHON_BIN}" "${SCRIPT_DIR}/orchestrator.py" \
    --config "${SCRIPT_DIR}/config.sh" "${PYTHON_ARGS[@]}" \
    </dev/null >"${ORCHESTRATOR_LOG}" 2>&1 &
ORCHESTRATOR_PID=$!
printf '%s\n' "${ORCHESTRATOR_PID}" >"${LAUNCHER_PID_FILE}"

printf '后台测试任务已启动。\n'
printf '主控 PID: %s\n' "${ORCHESTRATOR_PID}"
printf '主控日志: %s\n' "${ORCHESTRATOR_LOG}"
printf 'PID 文件: %s\n' "${LAUNCHER_PID_FILE}"
printf '任务状态目录: %s\n' "${SCRIPT_DIR}/runtime/status"
printf '模型服务日志: %s\n' "${SCRIPT_DIR}/logs/server"
printf 'Benchmark 日志: %s\n' "${SCRIPT_DIR}/logs/benchmark"
printf 'SSH 断开不会终止该任务。安全停止请向主控 PID 发送 SIGTERM。\n'
