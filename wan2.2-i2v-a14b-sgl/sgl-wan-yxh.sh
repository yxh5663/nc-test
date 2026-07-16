#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

# 关闭 RunAI Streamer，避免多 rank 重复创建巨大的加载缓冲区
export SGLANG_USE_RUNAI_MODEL_STREAMER=false
export RUNAI_STREAMER_DIST=0

sglang serve \
  --model-path /data1/Wan2.2-I2V-A14B-Diffusers \
  --num-gpus 16 \
  --performance-mode manual \
  --enable-cfg-parallel \
  --sp-degree 8 \
  --ulysses-degree 8 \
  --ring-degree 1 \
  --use-fsdp-inference true \
  --dit-layerwise-offload false \
  --dit-cpu-offload false \
  --text-encoder-cpu-offload true \
  --image-encoder-cpu-offload false \
  --vae-cpu-offload false \
  --port 30000
