#!/usr/bin/env bash
# LM_test.sh – Example: run language inference with gemini-2.5-pro
#
# Prerequisites:
#   export OPENAI_API_KEY="sk-xxxx"
#   export OPENAI_API_BASE="https://your-proxy/v1"

python3 LM_test.py \
  --input_json  "../data/语言/multimodal_dataset_new.json" \
  --images_dir  "../data/语言/images" \
  --output_jsonl "results/gemini-2.5-pro/predictions.jsonl" \
  --model        "gemini-2.5-pro" \
  --temperature  0.7 \
  --max_retries  2
