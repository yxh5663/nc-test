#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

SERVER_ARGS=(
  --model-path /data1/Wan2.2-I2V-A14B-Diffusers
  --text-encoder-cpu-offload
  --pin-cpu-memory
  --num-gpus 8
  --ulysses-degree=4
  --enable-cfg-parallel
)

SAMPLING_ARGS=(
  --image-path /cks/liudj/wan2.2-i2v-a14b-sgl/i2v_input.JPG
  --prompt "A curious raccoon"
  --save-output
  --output-path outputs
  --output-file-name "A curious raccoon.mp4"
)

sglang generate "${SERVER_ARGS[@]}" "${SAMPLING_ARGS[@]}"

