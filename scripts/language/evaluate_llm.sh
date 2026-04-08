#!/usr/bin/env bash
# LM_evaluate.sh – Example: run LLM-as-Judge for language predictions
#
# Prerequisites:
#   export OPENAI_API_KEY="sk-xxxx"

MODEL_DIR="results/gemini-2.5-pro"

python3 LM_evaluate.py \
  --input   "${MODEL_DIR}/predictions.jsonl" \
  --score   "${MODEL_DIR}/score.jsonl" \
  --metrics "${MODEL_DIR}/metrics.json" \
  --model   "gpt-4.1-mini"
