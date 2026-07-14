#!/bin/bash

export CUDA_VISIBLE_DEVICES=8,9,10,11,12,13,14,15

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# bf16

sglang serve --model-path /data1/Qwen3.5-27B --tp 8 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 \
  --mamba-scheduler-strategy extra_buffer \
  --enable-symm-mem \
  --mem-fraction-static 0.74 \
  --cuda-graph-max-bs 24


