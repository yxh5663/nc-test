#!/bin/bash

mkdir -p out
curl -X POST "http://127.0.0.1:30000/v1/videos" \
-H "Content-Type: application/json" \
-d '{
  "input_reference": "/cks/liudj/wan2.2-i2v-a14b-sgl/i2v_input.JPG",
  "prompt": "视频在一个明亮的白天户外足球场上展开，绿色的草坪上划有清晰的白色界线，自然光线在场地上投下运动员移动的身影。画面首先以中景跟拍镜头捕捉一名身穿红色短袖球衣、白色短裤及黑色足球鞋的运动员，他正带球在球场上高速奔跑。",
  "size": "720x1280",
  "num_frames": 81,
  "num_inference_steps": 35,
  "fps": 16,
  "seed": 42,
  "output_path": "./out",
  "output_file_name": "football.mp4"
}'


