# 大模型推理性能自动化测试系统

本项目把原有的三个手工脚本工程化为一个可运行、可恢复、可扩展的推理性能测试闭环。当前正式支持 SGLang 和 vLLM 两套推理框架，以及 NVIDIA CUDA、海光 DCU/AMD ROCm(HIP) 两类 GPU 环境。服务启动、完全就绪检测、预热、测试矩阵遍历、指标解析、CSV 持久化、失败记录、状态更新及服务回收均由同一个主控程序完成。

LLM 测试的默认入口只有一个，正式任务会通过 `nohup` 转入后台并立即返回 PID 和日志路径：

```bash
bash start.sh
```

原始脚本没有删除，完整参考副本位于 `legacy/`，工作区根目录中的原文件也保持不变。

## WAN2.2 I2V 测试入口

WAN 图生视频测试已经集成到本项目，但不复用 LLM 的 `config.sh`、`start.sh` 和 token 指标。它有独立入口：

```bash
cd wan2.2-i2v-a14b-sgl
# 先修改本目录的 config.sh
bash start.sh
```

WAN 主控会独立完成 SGLang diffusion 服务启动、完整就绪检测、预热、异步提交与轮询 `/v1/videos`、结果落盘和服务进程组回收。部署通过 `add_wan_case` 配置，视频负载通过 `add_wan_workload` 配置；支持 CUDA、ROCm/海光 DCU、后台或前台运行、dry-run、validate、按 case 选择和 resume。

与 LLM 测试的主要区别是：WAN 使用图片数据集和视频生成参数，指标为请求/视频吞吐及视频请求延迟，不包含 token 吞吐、TTFT、TPOT 或 ITL。完整配置、运行命令、产物说明和排错方法见 [WAN2.2 I2V 测试说明](wan2.2-i2v-a14b-sgl/README.md)。该目录原有的 `sgl-wan-yxh.sh`、`bench.sh`、`curl.sh`、`noserve.sh` 等脚本仅保留为手工参考，正式自动化测试请使用本目录的 `config.sh` 和 `start.sh`。

## 工作流程

```text
读取 config.sh
  -> 按 FRAMEWORK 选择 SGLang 或 vLLM adapter
  -> 校验模型、tokenizer、GPU、端口、目录和当前框架 CLI
  -> 为当前模型创建 run_id、manifest、状态文件和配置快照
  -> 在独立进程会话中启动所选框架服务，记录 PID/PGID
  -> 轮询健康端点与 /v1/models，连续稳定后执行最小生成
  -> 执行独立预热请求
  -> 逐个运行测试矩阵中的 benchmark
  -> 优先解析 JSON/JSONL，否则按字段名解析文本日志
  -> 每个有效组合立即写入并 fsync CSV；失败写入 JSONL
  -> 仅终止本任务记录的进程组
  -> 原子更新最终状态与 manifest
  -> 多模型时再顺序处理下一个模型
```

不会使用 `pkill`、`killall` 或模糊命令行匹配，也不会终止占用目标端口的其他服务。

## 目录结构

```text
.
├── start.sh                       # 唯一 Shell 入口，正式任务默认后台运行
├── config.sh                      # 唯一配置来源
├── orchestrator.py                # 生命周期主控和 resume
├── requirements.txt               # 标准库说明
├── adapters/
│   ├── base.py                    # CLI 能力探测和 adapter 公共契约
│   ├── factory.py                 # 按 FRAMEWORK 选择 adapter
│   ├── sglang_server.py           # SGLang 服务命令、通用就绪检测和预热
│   ├── sglang_benchmark.py        # SGLang benchmark 命令构造
│   ├── vllm_server.py             # vLLM serve 命令构造
│   └── vllm_benchmark.py          # vllm bench serve 命令构造
├── benchmark/
│   ├── metrics.py                 # 规范化指标模型
│   ├── parser.py                  # JSON/JSONL 与文本解析
│   ├── runner.py                  # 超时、取消和流式日志
│   └── result_writer.py           # CSV/JSONL 可靠写入
├── utils/
│   ├── config.py                  # Bash 配置加载、类型和矩阵校验
│   ├── config_dump.sh             # Bash 数组安全导出
│   ├── environment.py             # 环境检查与硬件信息采集
│   ├── process.py                 # PID/PGID 进程组管理
│   ├── naming.py                  # 文件名安全化和路径规则
│   ├── status.py                  # 原子 JSON 状态写入
│   └── logging.py                 # 日志配置
├── tests/
│   ├── fakes/fake_sglang.py       # 无 GPU 的 OpenAI API/benchmark 假实现
│   ├── config.mock.sh             # SGLang 最小模拟配置
│   ├── config.vllm.mock.sh        # vLLM 最小模拟配置
│   └── test_*.py                  # 单元和完整闭环测试
├── legacy/                        # 三个原始脚本副本
├── runtime/{launcher,pids,status}/# 主控 PID、服务 PID 与任务状态
├── logs/{orchestrator,server,benchmark}/ # 主控、服务和压测日志
├── results/                       # 按模型隔离的 CSV 和 failures JSONL
└── manifests/                     # manifest 与实际配置快照
```

`runtime/`、`logs/`、`results/` 和 `manifests/` 在真实执行时按需创建；dry-run 不创建任何文件。

## 环境与安装

推荐 Linux、Bash 4.3+、Python 3.10+，以及与目标 GPU、模型匹配的 PyTorch 和推理框架。CUDA 容器需要 NVIDIA 驱动；海光 DCU 容器需要对应 DTK/ROCm、HIP/RCCL 和海光版 PyTorch。项目主控自身只使用 Python 标准库，不需要额外安装 `requests`、`numpy`、`psutil` 等包。

SGLang 容器中确认：

```bash
python3 -c 'import sglang, torch; print(sglang.__version__, torch.__version__)'
sglang serve --help
python3 -m sglang.benchmark.serving --help
```

vLLM 容器中确认：

```bash
python3 -c 'import vllm, torch; print(vllm.__version__, torch.__version__)'
vllm serve --help
vllm bench serve --help
```

框架应按目标 GPU、PyTorch 和模型要求单独安装。系统不会假设某个固定版本：validate 和真实运行会读取所选框架两条 CLI 的 `--help`，在候选参数名中选择当前版本支持的名称。关键参数无法表达时任务直接配置失败。

## 选择 SGLang 或 vLLM

只修改 `config.sh` 中的 `FRAMEWORK`：

```bash
# SGLang
FRAMEWORK="sglang"

# 或 vLLM
FRAMEWORK="vllm"
```

命令入口分别为：

```bash
SGLANG_SERVER_COMMAND="sglang serve"
SGLANG_BENCHMARK_COMMAND=""  # 留空使用 python -m sglang.benchmark.serving
VLLM_SERVER_COMMAND="vllm serve"
VLLM_BENCHMARK_COMMAND="vllm bench serve"
```

`BENCHMARK_BACKEND=""` 时会跟随框架自动选择 `sglang` 或 `vllm`。SGLang 使用本地模型路径执行 tokenizer/chat-template 检查，并用 `--served-model-name` 单独传递 API 模型名，避免把短模型名误当成 Hugging Face 仓库。vLLM 同样分离本地 `--model` 与 API served name。

切换后先查看实际生成的服务和测试命令：

```bash
bash start.sh --dry-run
```

选择 vLLM 时，服务命令以 `vllm serve <本地模型路径>` 开头，测试命令以 `vllm bench serve` 开头；IO、request rate、并发和请求数仍来自同一套测试矩阵。[vLLM serve 参数参考](https://docs.vllm.ai/en/stable/cli/serve/)，[vLLM bench serve 参数参考](https://docs.vllm.ai/en/latest/cli/bench/serve/)。

## 配置模型

所有模型测试配置只修改 `config.sh`。脚本提供两种写法：

- `add_model`：一个模型只测试一组参数。
- `add_model_case`：同一个模型目录测试多组 TP/PP/DP/EP 或额外参数。

### 一个模型测试一组参数

```bash
add_model \
    "Qwen3.5-27B" \
    "4" "1" "1" "1" \
    "qwen3" "qwen3_coder" \
    "--mamba-scheduler-strategy extra_buffer" \
    ""
```

参数依次是：

```text
模型目录名 TP PP DP EP reasoning_parser tool_call_parser SGLang额外参数 vLLM额外参数
```

默认权重和 tokenizer 路径都是 `MODEL_ROOT/<模型目录名>`，默认 served name 和模型目录名相同。

### 同一个模型测试 TP4 和 TP8

同一个模型的每组测试必须有唯一的“测试配置名”，但真实模型目录名可以重复：

```bash
add_model_case \
    "Qwen3.5-27B-TP4" \
    "Qwen3.5-27B" \
    "4" "1" "1" "1" \
    "qwen3" "qwen3_coder" \
    "--mamba-scheduler-strategy extra_buffer" \
    ""

add_model_case \
    "Qwen3.5-27B-TP8" \
    "Qwen3.5-27B" \
    "8" "1" "1" "1" \
    "qwen3" "qwen3_coder" \
    "--mamba-scheduler-strategy extra_buffer" \
    ""
```

两组配置都会读取：

```text
/data1/Qwen3.5-27B
```

但会分别形成：

```text
Qwen3.5-27B-TP4  -> DP1_PP1_TP4_EP1
Qwen3.5-27B-TP8  -> DP1_PP1_TP8_EP1
```

程序严格顺序执行：启动 TP4 服务、完成全部矩阵、停止服务，再启动 TP8 服务。因此只需要准备最大单组配置所需的 8 张 GPU，不需要为两组配置准备 12 张 GPU。`GPU_VISIBLE_DEVICES` 必须至少包含 8 张卡。

测试配置名同时作为默认展示名和产物目录名，所以两组配置的 CSV、日志、manifest、状态文件和断点恢复信息不会覆盖。使用 `--model` 只运行其中一组时，传唯一配置名：

```bash
bash start.sh --model Qwen3.5-27B-TP8
```

`add_model_case` 的完整参数顺序是：

```text
测试配置名 模型目录名 TP PP DP EP reasoning_parser tool_call_parser SGLang额外参数 vLLM额外参数
```

末尾还可以依次追加四个可选参数：

```text
模型路径 tokenizer路径 served_name 展示名
```

例如模型不在 `MODEL_ROOT` 下时：

```bash
add_model_case \
    "Qwen3.5-27B-TP8" "Qwen3.5-27B" \
    "8" "1" "1" "1" "qwen3" "qwen3_coder" "" "" \
    "/data2/models/Qwen3.5-27B" \
    "/data2/models/Qwen3.5-27B" \
    "Qwen3.5-27B" \
    "Qwen3.5-27B-TP8"
```

各名称的含义：

- 测试配置名是唯一 key，用于选择配置、命名产物和恢复任务。
- 模型目录名决定默认模型路径、tokenizer 路径和 served name，可以重复。
- 展示名写入 CSV 和界面；默认等于测试配置名，必须能形成唯一目录。
- served name 是服务 OpenAI API 中的模型 ID，同一个模型的多组配置可以相同。
- 模型路径和 tokenizer 路径可以显式覆盖，也可以相同。
- 文件和目录使用经过安全化的显示名，不会把模型路径中的 `/`、空格或特殊字符直接作为目录层级。

原来的 `add_model` 完全兼容；它等价于测试配置名和模型目录名相同的 `add_model_case`。不同模型以及同模型的多组配置都会按书写顺序严格串行执行。

## 参数对比实验

同一模型、同一并行配置只改变服务参数时，先声明一个基础 case，再用
`add_model_variant` 创建实验组：

```text
add_model_variant 新配置名 基础配置名 完整SGLang-extra-args 完整vLLM-extra-args [展示名]
```

variant 会复制基础 case 的模型路径、tokenizer、served name、TP/PP/DP/EP
以及 parser，但第三、第四个参数会**完整替换**基础 case 的 extra args，而不是
追加。这使实验组既能增加参数，也能删除基础组中的参数。

推荐先拆出所有实验组公用的参数：

```bash
SGLANG_COMMON_ARGS="--mamba-scheduler-strategy extra_buffer"

add_model_case \
    "Qwen3.5-27B-baseline" "Qwen3.5-27B" \
    "4" "1" "1" "1" "qwen3" "qwen3_coder" \
    "${SGLANG_COMMON_ARGS}" ""

add_model_variant \
    "Qwen3.5-27B-symm" "Qwen3.5-27B-baseline" \
    "${SGLANG_COMMON_ARGS} --enable-symm-mem" ""

add_model_variant \
    "Qwen3.5-27B-no-radix-cg24" "Qwen3.5-27B-baseline" \
    "${SGLANG_COMMON_ARGS} --disable-radix-cache --cuda-graph-max-bs 24" ""

add_model_variant \
    "Qwen3.5-27B-fp8" "Qwen3.5-27B-baseline" \
    "${SGLANG_COMMON_ARGS} --dtype bfloat16 --quantization fp8" ""

add_model_variant \
    "Qwen3.5-27B-eagle" "Qwen3.5-27B-baseline" \
    "${SGLANG_COMMON_ARGS} --speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 8 --speculative-num-draft-tokens 16" ""
```

vLLM 的版本相关参数写入第四个参数，例如当前版本支持的
`--speculative-config`。JSON 值继续按 shell 参数引用即可：

```bash
add_model_variant \
    "Qwen3.5-27B-vllm-spec" "Qwen3.5-27B-baseline" \
    "" \
    "--dtype=auto --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":4}'"
```

空格写法（`--dtype bfloat16`）和等号写法（`--dtype=bfloat16`）都能识别。
每个 variant 都是独立测试配置，拥有自己的日志、CSV、manifest、状态和
resume 信息，并按声明顺序串行运行。

用于逐 case 对比时，以下全局自动注入项应保持中性，实验值只写入 variant：

```bash
ENABLE_SPECULATIVE="false"
ENABLE_SYMM_MEM="false"
DISABLE_RADIX_CACHE="false"
CUDA_GRAPH_MAX_BS=""
DTYPE=""
QUANTIZATION=""
TRUST_REMOTE_CODE="false"
CHAT_TEMPLATE=""
```

如果 extra args 已显式包含 dtype、量化、trust-remote-code、chat template、
显存比例、最大上下文或 SGLang 的推测解码/CUDA Graph 参数，逐 case 参数优先，
不会再重复注入对应全局值；vLLM 的 per-case `--trust-remote-code` 也会同步传给
benchmark。每次增加实验组后先执行 `bash start.sh --dry-run`，核对每组最终
命令，再使用 `--model` 单独试跑某一组或直接按顺序运行全部组。

框架/PyTorch/驱动版本不是单个模型参数，建议通过不同 venv 或容器分别运行。
当 `SGLANG_SERVER_COMMAND`、`SGLANG_BENCHMARK_COMMAND`、`VLLM_*_COMMAND`
指向外部环境时，主控进程无法自动读取容器/外部 venv 内的软件版本，必须在
`config.sh` 设置稳定的版本或镜像标识：

```bash
RUNTIME_ID="sglang-0.x-pytorch-2.x-image@sha256:..."
```

manifest 会同时记录自动探测的软件/GPU 信息和 `RUNTIME_ID`；兼容性检查使用
稳定的软件、加速栈和可用驱动版本字段，不把 DCU/GPU 温度、利用率等动态 SMI
输出用于 resume 判断。可探测版本、`RUNTIME_ID`、有效服务参数或当前框架命令
发生变化时，旧任务会拒绝 resume，避免将不同实验条件的结果追加到同一 CSV。

## TP、PP、DP、EP 与模型选项

```bash
declare -A MODEL_TP=(["Qwen3.5-27B-FP8"]="8")
declare -A MODEL_PP=(["Qwen3.5-27B-FP8"]="1")
declare -A MODEL_DP=(["Qwen3.5-27B-FP8"]="1")
declare -A MODEL_EP=(["Qwen3.5-27B-FP8"]="8")
```

结果统一记录为 `DP1_PP1_TP8_EP8`。程序检查每个维度均为正整数。SGLang 仍按最大并行维度检查最低可见设备数，并在 DP/PP 非 1 时提示以当前 worker 拓扑为准。vLLM 单机模式按 `TP × PP × DP` 检查最低可见 GPU 数；vLLM 的 expert parallel 没有独立 size 参数，`MODEL_EP>1` 时程序加入 `--enable-expert-parallel`，并要求 `MODEL_EP=MODEL_TP×MODEL_DP`。

解析器和工具调用参数必须按模型配置，不能全局硬编码：

```bash
declare -A MODEL_REASONING_PARSER=(["Qwen3.5-27B-FP8"]="qwen3")
declare -A MODEL_TOOL_CALL_PARSER=(["Qwen3.5-27B-FP8"]="qwen3_coder")
declare -A MODEL_SGLANG_EXTRA_ARGS=(
    ["Qwen3.5-27B-FP8"]="--mamba-scheduler-strategy extra_buffer ..."
)
declare -A MODEL_VLLM_EXTRA_ARGS=(
    ["Qwen3.5-27B-FP8"]="--enforce-eager"
)
```

两个 extra args 数组使用 shell 风格引号解析，并只把所选框架对应的参数传给服务 CLI；每个 `--option` 都会经过当前 CLI 能力校验。`ENABLE_SYMM_MEM`、`DISABLE_RADIX_CACHE`、`CUDA_GRAPH_MAX_BS` 和当前 speculative 配置组属于 SGLang。vLLM 的版本差异参数写入 `MODEL_VLLM_EXTRA_ARGS`；例如推测解码使用当前版本的 `--speculative-config`。`DTYPE`、`QUANTIZATION`、`TRUST_REMOTE_CODE` 和 `CHAT_TEMPLATE` 两套框架均会按 CLI 能力传入。

## GPU、显存和端口

CUDA 示例：

```bash
GPU_BACKEND="cuda"
GPU_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
GPU_MEMORY_FRACTION="0.75"
PYTORCH_ALLOC_CONF="expandable_segments:True"
```

海光 DCU/ROCm 示例：

```bash
GPU_BACKEND="rocm"
GPU_VISIBLE_DEVICES="0,1,2,3"
GPU_MEMORY_FRACTION="0.75"
PYTORCH_ALLOC_CONF="expandable_segments:True"
```

项目不自动替你选择 GPU 平台，必须显式设置 `GPU_BACKEND="cuda"` 或 `GPU_BACKEND="rocm"`。同一个 `GPU_VISIBLE_DEVICES` 会按平台转换：

- CUDA：设置 `CUDA_VISIBLE_DEVICES`。
- 海光/ROCm：同步设置 `HIP_VISIBLE_DEVICES`、`ROCR_VISIBLE_DEVICES` 和 `GPU_DEVICE_ORDINAL`。
- 两种平台都设置当前 PyTorch 推荐的 `PYTORCH_ALLOC_CONF`；同时保留对应平台旧版发行包使用的 allocator alias。
- `cpu` 仅供无 GPU 模拟测试使用。

启动子进程前会清除父进程遗留的另一平台可见设备变量，避免在容器里从 CUDA 切换 ROCm 后出现冲突。ROCm 运行环境检查接受海光 `hy-smi`、`rocm-smi` 或 `amd-smi`。Linux ROCm 官方推荐 `ROCR_VISIBLE_DEVICES`，而 vLLM ROCm 会保证 HIP 与其内部 CUDA 兼容接口一致；这些变量均由项目统一管理。[ROCm GPU 隔离变量说明](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/env_variables.html)，[vLLM ROCm 环境同步说明](https://docs.vllm.ai/en/latest/api/vllm/platforms/rocm/)。

其他运行环境变量也统一写在 `config.sh` 的 `ENV_VARS`：

```bash
declare -A ENV_VARS=(
    ["HF_ENDPOINT"]="https://hf-mirror.com"
    ["HF_HOME"]="/data1/huggingface-cache"
    ["NCCL_DEBUG"]="WARN"
    ["TOKENIZERS_PARALLELISM"]="false"
)
```

这些变量会同时传给服务 CLI 的 `--help` 能力探测、所选框架服务和 benchmark，避免三个阶段环境不一致。CUDA/HIP/ROCR/GPU ordinal 和 PyTorch allocator 变量属于保留项，必须使用上面的专用配置，不能在 `ENV_VARS` 重复覆盖。名称包含 token、secret、password、key、credential、authorization 或 proxy 的变量在 dry-run 和 manifest 中只保存脱敏标记与 SHA-256，不输出真实值；实际子进程仍收到原值。不要把包含密钥的 `config.sh` 提交到公共仓库。

服务监听和客户端访问必须分开：

```bash
SERVER_HOST="0.0.0.0"
CLIENT_HOST="127.0.0.1"
PORT="30003"
AUTO_FIND_PORT="false"
```

`SERVER_HOST` 只传给服务，健康检查和 benchmark 始终使用 `CLIENT_HOST`。配置加载器拒绝客户端使用 `0.0.0.0` 或 `::`。端口被占用且 `AUTO_FIND_PORT=false` 时明确失败，不杀占用进程；设为 `true` 时为本次运行选择空闲端口，并在 manifest 记录实际端口。

## 测试 IO、request rate、并发和请求数

输入输出 token 长度由 `input:output` 对组成：

```bash
TEST_IO_PAIRS=(
    "1024:1024"
    "2048:2048"
    "3500:1500"
)
```

请求速率和最大并发可分别配置多个值：

```bash
REQUEST_RATES=("1" "5" "10" "inf")
MAX_CONCURRENCIES=("1" "8" "16" "32" "64")
```

`inf` 会作为 `--request-rate inf` 真正传给 benchmark，绝不只写入文件名。当前版本没有 `--request-rate` 或等价参数时，该配置被拒绝，不会静默降级。

固定请求数：

```bash
NUM_PROMPTS_MODE="fixed"
NUM_PROMPTS_FIXED="100"
```

随并发放大请求数：

```bash
NUM_PROMPTS_MODE="multiplier"
NUM_PROMPTS_MULTIPLIER="5"
```

第二种模式使用 `num_prompts = max_concurrency * NUM_PROMPTS_MULTIPLIER`。每个 `(input, output, request_rate, max_concurrency, num_prompts)` 组合唯一，重复矩阵会在启动前失败。默认配置为 6 组 IO × 1 个 request rate × 8 个并发，共 48 组，复现原 `run_client.sh` 行为。

### 按 mean 延迟阈值提前结束当前并发轮次

`config.sh` 中的完整默认配置如下；默认关闭，但保留 TTFT、TPOT、ITL 三项 AND 判断及其阈值，便于随时开启：

```bash
EARLY_STOP_ENABLED="false"
EARLY_STOP_OPERATOR="and"
EARLY_STOP_METRICS="ttft,tpot,itl"
EARLY_STOP_MEAN_TTFT_MS="5000"
EARLY_STOP_MEAN_TPOT_MS="50"
EARLY_STOP_MEAN_ITL_MS="20"
```

需要启用时只需修改：

```bash
EARLY_STOP_ENABLED="true"
```

所有阈值单位都是毫秒，`5000ms` 即5秒；判断采用严格大于，因此值恰好等于阈值不会触发。上例等价于：

```text
mean TTFT > 5000ms
AND mean TPOT > 50ms
AND mean ITL > 20ms
```

改成任意一项超过即触发，并且只使用 TTFT 和 TPOT：

```bash
EARLY_STOP_OPERATOR="or"
EARLY_STOP_METRICS="ttft,tpot"
```

只使用 ITL：

```bash
EARLY_STOP_OPERATOR="and"
EARLY_STOP_METRICS="itl"
EARLY_STOP_MEAN_ITL_MS="20"
```

`EARLY_STOP_METRICS` 只允许 `ttft`、`tpot`、`itl`，可以用逗号或空格分隔，不能包含重复指标；启用时至少选择一项。`EARLY_STOP_OPERATOR` 只允许 `and` 或 `or`。启用时，每个所选指标对应的阈值都必须填写为有限正数（大于0，不能使用 `0`、负数、`nan` 或 `inf`）；未选择的指标阈值可以留空，但任何已经填写的阈值同样必须是有限正数。

这里的“一轮”是同一个 `(input, output, request_rate)` 下，按照 `MAX_CONCURRENCIES` 书写顺序执行的一组并发测试。某个成功组合触发规则后：

1. 当前触发组合仍正常写入 CSV。
2. 该轮后续并发组合记为 `skipped_cases`，不会执行。
3. 程序继续下一个 request rate 或 IO 组合，不会停止模型服务或整个程序。
4. benchmark 失败或指标解析失败不会触发延迟规则，仍由 `FAIL_FAST` 决定是否停止。

每次实际触发并跳过了后续组合时，mean 值、阈值、AND/OR 结果和被跳过组合会立即写入 manifest 的 `early_stop_events`；如果阈值只在该轮最后一档并发达到，因为已经没有后续组合，所以仅写日志、不创建跳过事件。状态文件和最终 manifest 会记录 `skipped_cases`；这些是预期跳过而不是失败。断点恢复会使用 CSV 中已完成组合的 mean 指标重新核验跳过依据，修改提前停止规则则会因为兼容性哈希变化而拒绝混用旧任务。

`IGNORE_EOS=false` 表示允许模型因 EOS 提前结束。SGLang adapter 会传 `--disable-ignore-eos`；vLLM adapter 在此情况下不传 `--ignore-eos`。两套框架最终语义一致。

`DATASET_NAME="random-ids"` 在 vLLM 中自动映射为 `random`。当前配置的 `RANDOM_RANGE_RATIO=1` 在 SGLang 表示固定目标长度，vLLM adapter 会转换成当前 vLLM 相同语义的 `0`，所以 IO 矩阵保持一致。vLLM benchmark 使用官方 `vllm bench serve`，并显式请求 P95/P99 的 TTFT、TPOT 和 ITL。[vLLM bench serve 参数参考](https://docs.vllm.ai/en/latest/cli/bench/serve/)。

## 命令用法

完整运行：

```bash
bash start.sh
```

命令会立即输出类似：

```text
后台测试任务已启动。
主控 PID: 12345
主控日志: .../logs/orchestrator/orchestrator_2026-07-14-10-00-00_shell12300.log
PID 文件: .../runtime/launcher/orchestrator_2026-07-14-10-00-00_shell12300.pid
```

主控使用 `nohup`，标准输入连接 `/dev/null`，标准输出和错误重定向到独立主控日志，因此 SSH 会话断开后任务继续运行。需要前台调试真实任务时使用：

```bash
bash start.sh --foreground
```

查看后台主控日志时使用启动命令实际打印的文件路径：

```bash
tail -f logs/orchestrator/orchestrator_<启动标识>.log
```

安全停止后台任务，应向打印出来的主控 PID 发送 SIGTERM：

```bash
kill -TERM "$(cat runtime/launcher/orchestrator_<启动标识>.pid)"
```

主控收到 SIGTERM 后会更新状态，并只停止本任务记录的模型服务进程组。不要直接使用 SIGKILL，除非主控的正常清理流程已经失效。

只运行一个模型：

```bash
bash start.sh --model Qwen3.5-27B-FP8
```

查看全部配置、服务命令、48 个测试组合、benchmark 命令和输出路径，不启动服务也不写文件：

```bash
bash start.sh --dry-run
```

`--dry-run`、`--validate-only` 和 `--help` 始终以前台方式运行，便于直接查看输出。

只执行模型/tokenizer、GPU、端口、Python、所选框架、benchmark CLI、参数兼容性和输出权限检查：

```bash
bash start.sh --validate-only
```

Python 入口等价：

```bash
python3 orchestrator.py --config config.sh
python3 orchestrator.py --dry-run
python3 orchestrator.py --validate-only
python3 orchestrator.py --model Qwen3.5-27B-FP8
```

## 服务完全就绪机制

服务由 `subprocess.Popen(..., start_new_session=True)` 在后台独立进程会话启动。系统保存 PID、PGID、命令、模型、Host、Port、日志和启动时间，不使用固定 `sleep 300`。

就绪条件全部满足后才进入正式测试：

1. 服务进程仍存活。
2. `/health` 或 `/health_generate` 可连接并返回成功。
3. `/v1/models` 返回本任务配置的 served model、模型路径或其路径末段。
4. 连续 `HEALTH_STABLE_COUNT` 次健康检查成功。
5. `/v1/chat/completions` 或 `/v1/completions` 最小请求成功。
6. 生成响应包含非空内容。

等待期间持续扫描服务日志末尾，提前识别 CUDA/HIP OOM、KV Cache 不足、模型或 tokenizer 路径错误、权重加载失败、CLI 参数不兼容、GPU 数不足、NCCL/RCCL 错误、worker 崩溃和端口占用。识别到明确错误即停止等待。

正式测试前执行 `WARMUP_REQUESTS` 次短生成。预热写入独立的 `*_warmup.jsonl`，不进入正式 CSV；任何预热失败都会阻止 benchmark。

## 指标解析与 CSV

每个模型、每次运行只有一个 CSV：

```text
results/<安全模型名>/<安全模型名>_YYYY-MM-DD-HH-MM-SS.csv
```

字段和顺序固定为：

```text
model,并行模式(dp/pp/tp/ep),input,output,request_rate,max_concurrency,num_prompts,Peak_concurrent_requests,duration_s,rps,generate_throughput_tok_s,total_throughput_tok_s,Peak_output_token_throughput,mean_ttft_ms,p95_ttft_ms,p99_ttft_ms,mean_tpot_ms,p95_tpot_ms,p99_tpot_ms,mean_itl_ms,p95_itl_ms,p99_itl_ms,total_input_tokens,total_output_tokens,input_throughput_tok_s,gpu_count,per_gpu_total_throughput_tok_s,per_gpu_output_throughput_tok_s,per_gpu_input_throughput_tok_s,per_gpu_qps,server_extra_args
```

含义如下：

- `model`：显示名；`并行模式(dp/pp/tp/ep)`：如 `DP1_PP1_TP8_EP8`。
- `input`、`output`：配置的每请求随机输入和输出目标 token 长度，不是本组实际处理总量。
- `request_rate`：实际传给 benchmark 的速率。
- `max_concurrency`、`num_prompts`：配置并发和本组请求数。
- `Peak_concurrent_requests`：benchmark 实测峰值，不会用 Successful requests 冒充。
- `duration_s`、`rps`：持续时间和聚合请求吞吐；这里的 `rps` 即整组 QPS。
- `generate_throughput_tok_s`、`input_throughput_tok_s`、`total_throughput_tok_s`：输出、输入及总 token 吞吐。
- `Peak_output_token_throughput`：峰值输出 token 吞吐。
- `mean/p95/p99_ttft_ms`：首 token 延迟。
- `mean/p95/p99_tpot_ms`：每输出 token 时间。
- `mean/p95/p99_itl_ms`：token 间延迟。
- `total_input_tokens`、`total_output_tokens`：本次 benchmark 实际处理的输入、输出 token 汇总值，来自框架结果，不使用 `input/output × num_prompts` 估算。
- `gpu_count`：本配置实际参与推理的 GPU/DCU 数。通常为 `TP × PP × DP`；EP 复用已有 rank，不重复相乘。SGLang 使用 `--enable-dp-attention` 时 DP 复用 TP rank，因此为 `TP × PP`。
- `per_gpu_total_throughput_tok_s`、`per_gpu_output_throughput_tok_s`、`per_gpu_input_throughput_tok_s`、`per_gpu_qps`：对应聚合指标除以 `gpu_count` 后的单卡值。
- `server_extra_args`：当前框架该测试配置的完整 extra args，使用可安全还原参数边界的 shell 形式写入，并固定为最后一列。例如 MTP/NEXTN 的四个 `--speculative-*` 参数会完整保留在这里。

如果当前 benchmark 支持 `--save-result` 和 `--result-filename`，原始 JSON/JSONL 优先保存在 `logs/benchmark/<模型>/raw/` 并作为权威指标来源。没有结构化能力时，文本解析器按完整字段名和正则读取，兼容 `Mean TTFT (ms): 123.45`、`Mean TTFT: 123.45` 和 `Mean TTFT (ms) 123.45`，不依赖空格列位。

持续时间、RPS、实际输入/输出 token 总量、输入/输出/总吞吐以及 mean TTFT/TPOT/ITL 是有效行的核心指标；缺少时组合记录为解析失败，不写伪造的 0。vLLM 结果没有单独提供输入吞吐时，程序使用同一结果中的 `total_input_tokens / duration_s` 推导。当前版本未输出的非核心 percentile/peak 字段保持空白，并在 failures JSONL 中记录 `optional_metrics_missing` 诊断。

CSV 使用标准库 `csv`，UTF-8 编码。每组成功后立即打开追加、flush 并 `fsync`，中途终止不会丢失之前完成的组合。由于新增的实际 token 和单卡列无法从旧 CSV 可靠恢复，本版本会拒绝向旧表头或旧 compatibility schema 的任务继续追加；请为旧任务保留原产物并开始一个新 run。

## 日志、状态、失败和 manifest

后台主控自身的综合日志位于：

```text
logs/orchestrator/orchestrator_<启动时间>_shell<Shell PID>.log
```

它记录模型切换、生命周期阶段、错误以及启用 `STREAM_OUTPUT=true` 时的 benchmark 控制台输出。模型服务和每个测试组合仍使用下述独立日志，便于定位问题。

日志命名包含模型、完整并行模式、request rate、并发、IO 与时间：

```text
logs/benchmark/<模型>/
  <模型>_DP1_PP1_TP8_EP8_Rinf_C32_IN2048_OUT1024_<时间>.log
logs/benchmark/<模型>/raw/
logs/server/<模型>/
  <模型>_DP1_PP1_TP8_EP8_<时间>_server.log
```

预热日志为：

```text
logs/server/<模型>/<run_id>_warmup.jsonl
```

模型端口只在该模型的服务启动至测试结束期间监听。每个模型完成后服务会被关闭；多模型场景切换时先关闭上一个模型，全部任务结束后端口不再占用，无需人工一直开着端口。

失败组合追加到：

```text
results/<模型>/<run_id>_failures.jsonl
```

记录模型、完整组合、错误类型、错误消息、返回码、命令、日志路径、时间和当时服务是否存活。`FAIL_FAST=false` 时普通组合失败后继续下一组；服务死亡属于不可恢复错误，会立即结束当前模型。`FAIL_FAST=true` 时第一组失败后停止当前模型剩余组合。失败不会向正式 CSV 写入虚假数据。

Web/Agent 可读取：

```text
runtime/status/<run_id>.json
```

阶段包括 `validating`、`starting`、`health_check`、`warming_up`、`benchmarking`、`stopping`、`completed`、`failed` 和 `cancelled`。状态先写同目录临时文件、flush/fsync，再 `os.replace` 原子覆盖，读者不会看到半个 JSON。

`manifests/<run_id>.json` 保存模型和 tokenizer、served name、框架与版本、Python/PyTorch、CUDA/ROCm、GPU、主机、OS、CPU、内存、并行参数、显存比例、上下文长度、完整启动命令、测试矩阵、开始/结束时间、全部输出路径、成功/失败数和最终状态。实际使用的配置同时复制到：

```text
manifests/<run_id>_config.sh
```

## 中断、超时和服务回收

Ctrl+C、SIGINT、SIGTERM、Python 异常、benchmark 超时、服务提前退出都会进入同一清理路径：

1. 已完成 CSV 行此前已经 flush/fsync。
2. 更新任务状态和错误信息。
3. 向本次 `start_new_session` 创建且记录的 PGID 发送 SIGTERM。
4. 等待 `STOP_TIMEOUT_S`。
5. 仍不退出时只向该 PGID 发送 SIGKILL。
6. 清零状态中的运行 PID，并写入最终 manifest。

Windows 模拟测试使用记录的 PID；Linux 生产环境使用 PGID。无论哪种方式都不会做全局框架/Python 进程匹配。

## 恢复中断任务

显式恢复：

```bash
bash start.sh --resume <run_id>
# 或
python3 orchestrator.py --resume <run_id>
```

也可以设 `RESUME=true`，系统会查找指定模型最近的未完成任务；生产自动化更推荐显式 run_id。

恢复时读取历史 manifest、状态、CSV 和配置快照，逐字段比较模型、路径、served name、TP/PP/DP/EP、GPU 选择、当前框架实际使用的 server/benchmark 命令、有效服务参数、预热次数、benchmark 参数、完整测试矩阵以及 Python/框架/PyTorch/加速栈/可用驱动版本指纹。存在实质差异会拒绝恢复并列出差异。旧版 manifest 没有完整兼容性 schema 或运行时指纹时也会安全拒绝，避免把不同实验条件写入旧 CSV。

Host、Port、自动选端口、日志开关、超时和 `FAIL_FAST` 等生命周期控制项不决定已成功行的实验语义，因此允许调整后继续未完成组合。通过兼容性检查后，程序从 CSV 构建已完成 key 集合，跳过成功组合，从第一个未完成组合继续，且拒绝重复写入。如果 CSV 已包含全部组合，不启动服务，直接完成恢复。

## 常见故障

### CUDA OOM

依次考虑降低 `GPU_MEMORY_FRACTION`、最大并发、输入/输出长度或 `MAX_MODEL_LEN`，确认其他进程的显存占用，并检查量化/dtype 是否符合模型。不要用全局 kill 清理共享机器。

### KV Cache 不足

减小输入/输出长度、并发或上下文上限；必要时增加 TP/GPU。`DISABLE_RADIX_CACHE=true` 会影响缓存行为，应按目标场景评估，不要机械复制默认值。

### CLI 参数不兼容

先运行：

```bash
sglang serve --help
python3 -m sglang.benchmark.serving --help
# 或
vllm serve --help
vllm bench serve --help
```

项目会自动处理一组已知等价名称，例如 TP、显存比例、最大模型长度和 request rate；无法对应的 `MODEL_SGLANG_EXTRA_ARGS` 或 `MODEL_VLLM_EXTRA_ARGS` 会明确失败。升级框架后先执行 `--validate-only` 和 `--dry-run`，检查 manifest 中的框架版本和最终命令。

### 模型接口健康但生成失败

检查 served model name、chat template、reasoning/tool parser 与模型类型。完全就绪判定包含真实生成，所以不会在这种状态下进入长时间 benchmark。

## 测试与验收

Shell 和 Python 静态检查：

```bash
bash -n start.sh
bash -n config.sh
bash -n utils/config_dump.sh
python3 -m compileall .
```

无 GPU 的单元及完整模拟闭环：

```bash
python3 -m unittest discover -s tests -v
```

模拟测试会在临时目录启动一个只监听 `127.0.0.1` 的假 OpenAI-compatible 服务，执行就绪检查、最小生成、预热、含结构化结果的 benchmark、CSV/manifest/status 写入、PID 回收和 resume 跳过；不会加载真实模型或使用 GPU。

生产配置预检查：

```bash
bash start.sh --dry-run
bash start.sh --validate-only
```

只有目标机具备模型、GPU 和所选框架时，才执行最小真实测试。可先临时把矩阵改成：

```bash
TEST_IO_PAIRS=("128:32")
REQUEST_RATES=("1")
MAX_CONCURRENCIES=("1")
NUM_PROMPTS_MODE="fixed"
NUM_PROMPTS_FIXED="2"
```

## 框架实现边界与继续扩展

SGLang 和 vLLM 已通过 `adapters/factory.py` 接入同一主控。server adapter 负责 CLI 参数，二者共用 OpenAI-compatible 的健康检查、最小生成和预热；benchmark adapter 分别生成 `sglang.benchmark.serving` 与 `vllm bench serve` 命令。规范化输出统一使用 `BenchmarkMetrics`，CSV、状态、失败、进程和恢复逻辑无需复制。

继续接入 TensorRT-LLM、LMDeploy 或多机模式时应遵循同一边界：框架 adapter 处理框架差异，环境模块处理硬件，主控只消费统一接口。多机实现还需引入每节点进程身份、协调状态和安全回收，不应复用单机 PGID 假设。

接入 Web API 时，可在独立 API 层调用 `Orchestrator` 或把每个 run 放入任务队列；前端轮询原子的 `runtime/status/<run_id>.json`，展示 `current_case`、完成/失败数和 PID。停止接口只设置任务的取消事件或向其已记录进程发信号，不能接受任意 PID。结果页读取 manifest、CSV 和 failures JSONL。若并发创建任务，需要再加入端口/GPU 资源锁和 run_id 分配锁。
