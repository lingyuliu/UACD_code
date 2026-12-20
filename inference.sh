#!/bin/bash

torchrun --nnodes=1 --nproc_per_node=1 --master_port 29519 \
    sample/inference_wan.py \
    --height 480 \
    --width 832 \
    --num_frames 81 \
    --num_inference_steps 4 \
    --guidance_scale 1 \
    --embedded_cfg_scale 6 \
    --flow_shift 7 \
    --flow-reverse \
    --prompt_path ./prompt.txt \
    --output_path outputs_video \
    --model_path Wan2.1-T2V-1.3B-Diffusers/ \
    --dit_checkpoint_dir model/