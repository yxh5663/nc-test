#!/bin/bash

#export CUDA_VISIBLE_DEVICES=8,9,10,11,12,13,14,15

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# bf16
model='/data1/Qwen3.5-27B-FP8'
tp=8
pp=1
dp=2
ep=8
nodes=1
rank=0
#master_ip=
host_ip=0.0.0.0
port=30003
max_model_len=
gpu_mem=0.75
time=$(date "+%m%d-%H%M")
mode="cudagraph"
logpath="server/$model-tp$tp-pp$pp-ep$ep-$(hostname)"


if [ ! -f ${logpath} ]; then
    mkdir ${logpath} -p
fi


sglang serve --model-path $model --tp $tp --dp-size $dp --ep-size $ep \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --mamba-scheduler-strategy extra_buffer \
  --enable-symm-mem \
  --host $host_ip --port $port \
  --mem-fraction-static $gpu_mem \
  --cuda-graph-max-bs 24  --disable-radix-cache \
   2>&1 | tee ${logpath}-model_len$max_model_len-mem$gpu_mem-$time.log

# fp8 

# sglang serve --model-path /data1/Qwen3.5-27B-FP8 --tp 8 --ep 8  --reasoning-parser qwen3   --tool-call-parser qwen3_coder   --speculative-algorithm NEXTN   --speculative-num-steps 3   --speculative-eagle-topk 1   --speculative-num-draft-tokens 4   --mamba-scheduler-strategy extra_buffer   --enable-symm-mem   --mem-fraction-static 0.74 --cuda-graph-max-bs-decode 16  --disable-radix-cache


