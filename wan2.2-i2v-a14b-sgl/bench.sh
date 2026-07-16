#!/bin/bash

# 需要先sglang serve 启服务在调用接口批量测试
# t2v 
# python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
#    --backend sglang-video --dataset vbench --task t2v --num-prompts 20 --max-concurrency 20

# i2v
python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
    --base-url http://127.0.0.1:30000 \
    --backend sglang-video \
    --dataset vbench \
    --dataset-path /data/i2v_images \
    --task image-to-video \
    --num-prompts 4 \
    --max-concurrency 4 \
    --num-inference-steps 35 \
    --num-frames 81 \
    --fps 16 \
    --output-file result.json
