# WAN2.2 I2V 自动化测试

本目录是 WAN 图生视频（I2V）性能测试的独立入口。它与仓库根目录的 LLM 测试共用进程管理、状态文件和命名等基础设施，但使用独立的配置、启动脚本、异步视频客户端和结果指标。

正式入口只有以下两个文件：

- `config.sh`：配置部署、视频负载、GPU、数据集和测试矩阵。
- `start.sh`：启动 WAN 自动化测试，正式任务默认转入后台。

完整流程为：启动 SGLang diffusion 服务 → 等待健康接口和完整就绪日志 → 执行独立预热 → 异步提交并轮询视频任务 → 保存逐请求与汇总结果 → 回收本任务的服务进程组。

## 环境要求

- Linux、Bash 4.3+、Python 3.10+。
- 支持 WAN2.2 I2V 的 SGLang diffusion 环境及匹配的 PyTorch。
- Python 包 `aiohttp`，用于项目自带的异步客户端。
- CUDA 环境需要 `nvidia-smi`；海光 DCU/AMD ROCm 环境需要 `hy-smi`、`rocm-smi` 或 `amd-smi` 中的至少一个。
- 模型和测试图片必须已经挂载到容器内的本地路径。

建议先确认：

```bash
python3 -c 'import sglang, torch, aiohttp; print(sglang.__version__, torch.__version__, aiohttp.__version__)'
sglang serve --help
```

## 快速开始

先修改本目录的 `config.sh`，然后在本目录执行：

```bash
bash start.sh --validate-only
bash start.sh --dry-run
bash start.sh
```

最后一条命令通过 `nohup` 在后台启动主控，立即输出主控 PID、综合日志、状态目录和各类日志目录。SSH 断开不会终止任务。

查看主控日志：

```bash
tail -f logs/orchestrator/orchestrator_*.log
```

## 配置部署方案

每组服务部署使用 `add_wan_case`：

```bash
add_wan_case \
    CASE_KEY MODEL_DIR \
    NUM_GPUS SP_DEGREE ULYSSES_DEGREE RING_DEGREE \
    CFG_PARALLEL FSDP_INFERENCE \
    SERVER_EXTRA_ARGS \
    [MODEL_PATH] [DISPLAY_NAME]
```

参数含义：

- `CASE_KEY`：唯一测试配置名，同时用于隔离日志、结果和恢复记录。
- `MODEL_DIR`：默认模型目录名；未指定 `MODEL_PATH` 时模型路径为 `MODEL_ROOT/MODEL_DIR`。
- `NUM_GPUS`：服务使用的设备数。
- `SP_DEGREE`、`ULYSSES_DEGREE`、`RING_DEGREE`：序列并行配置，必须满足 `SP = Ulysses × ring`，且 `NUM_GPUS` 必须能被 `SP` 整除。
- `CFG_PARALLEL`：是否启用 CFG parallel，填写 `true` 或 `false`。启用时要求 `NUM_GPUS/SP_DEGREE=2`，关闭时要求该比值为1。
- `FSDP_INFERENCE`：是否启用 FSDP inference，填写 `true` 或 `false`。
- `SERVER_EXTRA_ARGS`：只传给 `sglang serve` 的额外参数，按一个带 shell 引号语义的字符串填写。
- `MODEL_PATH`：可选，覆盖默认模型路径。
- `DISPLAY_NAME`：可选，覆盖结果中的展示名；默认等于 `CASE_KEY`。

默认配置为：

```bash
MODEL_ROOT="/data1"

add_wan_case \
    "Wan2.2-I2V-A14B-16GPU" "Wan2.2-I2V-A14B-Diffusers" \
    "16" "8" "8" "1" \
    "true" "true" \
    "--performance-mode manual --dit-layerwise-offload false --dit-cpu-offload false --text-encoder-cpu-offload true --image-encoder-cpu-offload false --vae-cpu-offload false"
```

它加载 `/data1/Wan2.2-I2V-A14B-Diffusers`，使用16张卡、SP=8、Ulysses=8、ring=1、CFG parallel 和 FSDP inference。

### 同一模型测试多组卡数

同一个 `MODEL_DIR` 可以重复使用，但每组必须使用不同的 `CASE_KEY`：

```bash
add_wan_case "Wan2.2-I2V-A14B-4GPU"  "Wan2.2-I2V-A14B-Diffusers" "4"  "2" "2" "1" "true" "true" "--performance-mode manual"
add_wan_case "Wan2.2-I2V-A14B-8GPU"  "Wan2.2-I2V-A14B-Diffusers" "8"  "4" "4" "1" "true" "true" "--performance-mode manual"
add_wan_case "Wan2.2-I2V-A14B-16GPU" "Wan2.2-I2V-A14B-Diffusers" "16" "8" "8" "1" "true" "true" "--performance-mode manual"
```

主控按声明顺序逐组运行，上一组服务回收后再启动下一组，因此不会同时占用 `4+8+16` 张卡。`GPU_VISIBLE_DEVICES` 需要至少覆盖最大的一组，本例需要16张可见卡。

## 配置视频负载

每组视频生成参数使用 `add_wan_workload`：

```bash
add_wan_workload \
    WORKLOAD_KEY WIDTH HEIGHT \
    NUM_FRAMES NUM_INFERENCE_STEPS FPS SEED
```

默认负载是 1280×720、81帧、35步、16 FPS、seed=42：

```bash
add_wan_workload "720p-81f-35step" "1280" "720" "81" "35" "16" "42"
```

可以声明多组 workload。每个部署方案会遍历所有 workload、`REQUEST_RATES` 和 `MAX_CONCURRENCIES` 的笛卡尔积：

```bash
add_wan_workload "720p-81f-35step" "1280" "720" "81" "35" "16" "42"
add_wan_workload "480p-49f-20step" "832"  "480" "49" "20" "16" "42"

NUM_PROMPTS="4"
REQUEST_RATES=("inf" "1")
MAX_CONCURRENCIES=("1" "4")
```

`REQUEST_RATES=("inf")` 表示不主动限制请求到达速率；有限速率使用固定随机种子的确定性泊松到达间隔。`MAX_CONCURRENCIES` 限制从提交到轮询结束的完整在途任务数。

## 图片数据集和请求内容

数据集目录由以下变量设置：

```bash
DATASET_PATH="/data/i2v_images"
```

客户端只扫描目录第一层的 JPG、JPEG、PNG 和 WEBP 文件，并按文件名确定性排序。prompt 默认取图片文件名去掉扩展名后的内容；图片数量少于 `NUM_PROMPTS` 时按固定顺序循环使用，目录不存在或没有支持的图片会在启动前失败。

项目不调用官方 VBench CLI，而是使用自带异步客户端：

1. `POST /v1/videos` 提交任务。
2. `GET /v1/videos/{id}` 轮询任务状态。
3. 请求中显式传入 `input_reference`、`prompt`、`size=WIDTHxHEIGHT`、`num_frames`、`num_inference_steps`、`fps` 和 `seed`，避免测试步数等参数被遗漏。
4. 只有状态为 `completed` 且响应包含至少一个有效输出文件或 URL 引用时才判定成功；`failed`、请求超时、轮询超时或输出引用缺失均记录为失败。

正式压测前默认执行一次1-step预热：

```bash
WARMUP_REQUESTS="1"
WARMUP_NUM_INFERENCE_STEPS="1"
```

预热使用同一异步客户端，但不会计入正式指标。

## CUDA、ROCm 和海光 DCU

GPU 平台必须在 `config.sh` 中显式选择，程序不会自动识别：

```bash
# NVIDIA CUDA
GPU_BACKEND="cuda"
GPU_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

# 海光 DCU / AMD ROCm
GPU_BACKEND="rocm"
GPU_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
```

CUDA 模式设置 `CUDA_VISIBLE_DEVICES`；ROCm 模式同步设置 `HIP_VISIBLE_DEVICES`、`ROCR_VISIBLE_DEVICES` 和 `GPU_DEVICE_ORDINAL`，并清除另一平台遗留的可见设备变量。`PYTORCH_ALLOC_CONF` 会映射到当前平台对应的 PyTorch allocator 环境变量。

额外环境变量统一写入：

```bash
declare -A ENV_VARS=(
    ["SGLANG_USE_RUNAI_MODEL_STREAMER"]="false"
    ["RUNAI_STREAMER_DIST"]="0"
)
```

## 启动选项

### 后台运行（默认）

```bash
bash start.sh
```

任务在独立进程中运行，SSH 断开后继续。需要安全停止时，向 `start.sh` 输出并保存在 `runtime/launcher/` 的主控 PID 发送 SIGTERM：

```bash
kill -TERM <主控PID>
```

主控收到 SIGINT/SIGTERM 后会取消当前请求，并只回收本任务记录的服务进程组：先发送 SIGTERM，等待 `STOP_TIMEOUT_S`，仍未退出才发送 SIGKILL。

### 前台运行

```bash
bash start.sh --foreground
```

适合首次调试或直接观察控制台输出，按 Ctrl+C 会进入同一安全清理流程。

### 检查配置和最终命令

```bash
bash start.sh --validate-only
bash start.sh --dry-run
```

`--validate-only` 检查配置关系、模型和图片路径、设备数量、端口、依赖以及当前 `sglang serve` 的 CLI 能力；`--dry-run` 展示将要运行的服务命令、测试矩阵和请求参数而不启动真实服务。两种模式始终在前台返回结果。

### 只运行指定部署

```bash
bash start.sh --case Wan2.2-I2V-A14B-8GPU
```

`--case` 推荐使用唯一 `CASE_KEY`；也可以使用唯一的 `DISPLAY_NAME`。如果多个部署共用同一展示名，必须改用 `CASE_KEY`。

### 恢复中断任务

```bash
bash start.sh --resume <run_id>
```

恢复时会校验配置兼容性，只跳过已经严格成功的 workload、request rate 和并发组合。部分成功、失败或缺少有效输出的组合不会被当作已完成。也可以在 `config.sh` 中设置 `RESUME="true"` 使用程序定义的自动恢复行为，生产环境更推荐显式指定 run ID。

可组合使用，例如：

```bash
bash start.sh --foreground --case Wan2.2-I2V-A14B-16GPU
```

## 服务就绪、端口和超时

服务只有同时满足以下条件才会进入预热：

- 服务进程仍然存活。
- `/health` 连续成功 `HEALTH_STABLE_COUNT` 次。
- 服务日志出现 `READY_LOG_MARKER`，默认是 `The server is fired up and ready to roll!`。

相关配置：

```bash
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
```

端口被占用且 `AUTO_FIND_PORT=true` 时会改用空闲端口；设为 `false` 时端口冲突直接失败。不要为了跳过模型加载等待而删除就绪日志标志，因为 `/health` 可能早于完整初始化成功。

## 产物目录

`ARTIFACT_ROOT="."` 表示所有产物都位于本 WAN 目录，且相对路径以 `config.sh` 所在目录为基准：

```text
wan2.2-i2v-a14b-sgl/
├── logs/
│   ├── orchestrator/             # 后台主控综合日志
│   ├── server/<case_key>/        # SGLang diffusion 服务日志
│   └── benchmark/<case_key>/     # 客户端日志及 raw 逐请求/汇总结果
├── runtime/
│   ├── launcher/                 # 后台主控 PID
│   ├── pids/                     # 服务 PID/PGID
│   └── status/                   # 原子更新的任务状态 JSON
├── manifests/                    # manifest 和实际 config.sh 快照
├── results/<case_key>/           # 成功 CSV 与 failures JSONL
├── outputs/<run_id>/             # 服务生成的视频
└── inputs/uploads/<run_id>/      # 服务接收或保存的输入
```

`CASE_KEY` 和 `run_id` 会隔离同一模型的多组卡数配置，不会覆盖彼此的日志或结果。

## 结果和指标

每个正式组合都会保存逐请求 JSONL 和 summary JSON。只有满足以下全部条件时才写入正式 CSV：

- 客户端进程正常完成。
- 完成请求数等于 `NUM_PROMPTS`。
- 失败请求数为0。
- 每个完成请求至少包含一个有效输出引用。

部分成功仍保留逐请求原始结果和 `failures.jsonl`，但不会向正式 CSV 写入一条看似成功的数据。

CSV 记录部署、模型、workload、分辨率、帧数、推理步数、FPS、seed、请求数、request rate、最大并发、总耗时和完成输出数，并提供以下核心性能指标：

- `request_throughput_req_s`：每秒完成请求数。
- `output_throughput_outputs_s`：每秒生成视频数。
- `mean_latency_s`、`median_latency_s`。
- `p50_latency_s`、`p90_latency_s`、`p95_latency_s`、`p99_latency_s`。

WAN 指标不包含 LLM 的 token 吞吐、TTFT、TPOT 或 ITL，两类结果不能按这些字段直接横向比较。

manifest 保存实际部署命令、配置快照、环境和框架版本、GPU信息、输入图片路径及 SHA-256、兼容性哈希、输出路径、成功/失败计数和最终状态。恢复任务时使用兼容性哈希防止把不同模型、并行配置或负载错误地当成同一次测试。

## 日志排错

建议按以下顺序查看：

1. `logs/orchestrator/`：确认当前 case、阶段、最终异常和关联文件路径。
2. `logs/server/<case_key>/`：检查模型加载、显存、SGLang CLI、NCCL/RCCL 和 worker 错误。
3. `logs/benchmark/<case_key>/`：检查提交内容、任务状态、超时和服务返回值。
4. `runtime/status/<run_id>.json`：确认当前阶段、成功/失败计数及运行 PID。
5. `results/<case_key>/*_failures.jsonl`：查看精确失败组合和逐请求错误。

常见问题：

- 一直等待服务：必须同时满足稳定 `/health` 和完整就绪日志；先查看 server log 是否仍在加载模型。
- 服务进程提前退出或 `return_code=-9`：优先检查 server log 的 OOM、宿主机/容器 OOM kill 和 GPU 可见性。
- 并行参数校验失败：检查 `SP = Ulysses × ring`、`NUM_GPUS % SP == 0`，以及可见设备数是否覆盖 `NUM_GPUS`。
- CLI 参数不兼容：运行 `sglang serve --help`，再用 `--validate-only` 确认当前镜像支持每个 `SERVER_EXTRA_ARGS` 参数。
- 图片目录为空：确认 `DATASET_PATH` 是容器内路径，并包含支持的图片扩展名。
- 请求完成但无正式 CSV：检查逐请求 JSONL；任务必须全部成功且每个请求具有有效输出引用。
- ROCm/DCU 启动失败：确认使用匹配的 DTK/ROCm、HIP/RCCL、PyTorch 和 SGLang 镜像，并检查 `hy-smi` 或 `rocm-smi`。

## 旧脚本说明

目录中原有的以下文件保持不变，仅作为手工命令参考：

- `sgl-wan-yxh.sh`、`sglang-wan2.2.sh`：手工启动或示例服务参数。
- `bench.sh`：官方 benchmark CLI 示例。
- `curl.sh`：单个 `/v1/videos` 请求示例。
- `noserve.sh`：`sglang generate` 离线生成示例。

这些脚本不具备本自动化入口的完整就绪检测、异步矩阵、结果隔离、状态记录、恢复和安全进程回收能力。正式测试请使用本目录的 `config.sh` 和 `start.sh`。
