#!/usr/bin/env bash
# eval.sh – Example: vLLM inference for math tasks with Qwen2.5-VL-7B-Instruct

MODEL_NAME="Qwen2.5-VL-7B-Instruct"
MODEL_PATH="/path/to/Qwen2.5-VL-7B-Instruct"   # <-- update to your local model path

python baseline_test.py \
    --input_json  "../data/数学/math_data/adjusted_multimath_symbol.json" \
    --images_dir  "../data/数学/math_data/images" \
    --save_dir    "results/${MODEL_NAME}" \
    --model_name  "${MODEL_PATH}" \
    --clm_max_length 2048 \
    --eval_lang   chn \
    --additional_stop_sequence "<|im_end|>"
