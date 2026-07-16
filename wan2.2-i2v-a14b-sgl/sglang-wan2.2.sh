#!/bin/bash

# export CUDA_VISIBLE_DEVICES=4,5,6,7

sglang serve \
  --model-path /data1/Wan2.2-I2V-A14B-Diffusers \
  --dit-layerwise-offload false \
  --num-gpus 16 \
  --ulysses-degree 8 \
  --enable-cfg-parallel

