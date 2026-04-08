#!/usr/bin/env bash
# infer.sh – Example: run inference for all four Emoji/Cultural sub-datasets
#
# Prerequisites:
#   export OPENAI_API_KEY="sk-xxxx"
#   export OPENAI_API_BASE="https://your-proxy/v1"   # optional

set -e

MODEL="gpt-4o"
DATA_ROOT="../../data/表情/data"
RESULTS_ROOT="results"

# ── Chinese 4-character idioms ──────────────────────────────────────────────
python infer.py \
    --subset        Chinese_idiom_4 \
    --data_dir      "${DATA_ROOT}/Chinese_idiom_4" \
    --xlsx          chengyu.xlsx \
    --images_dir    chengyu_4 \
    --output_jsonl  "${RESULTS_ROOT}/Chinese_idiom_4/predictions.jsonl" \
    --model         "${MODEL}" \
    --shot          1

# ── Chinese variable-length idioms ──────────────────────────────────────────
python infer.py \
    --subset        Chinese_idiom_multi \
    --data_dir      "${DATA_ROOT}/Chinese_idiom_multi" \
    --xlsx          chengyu_fei4.xlsx \
    --images_dir    chengyu_fei4 \
    --output_jsonl  "${RESULTS_ROOT}/Chinese_idiom_multi/predictions.jsonl" \
    --model         "${MODEL}" \
    --shot          1

# ── English idioms ───────────────────────────────────────────────────────────
python infer.py \
    --subset        English_idiom \
    --data_dir      "${DATA_ROOT}/English_idiom" \
    --xlsx          idiom.xlsx \
    --images_dir    idiom \
    --output_jsonl  "${RESULTS_ROOT}/English_idiom/predictions.jsonl" \
    --model         "${MODEL}" \
    --shot          1

# ── English words ────────────────────────────────────────────────────────────
python infer.py \
    --subset        English_word \
    --data_dir      "${DATA_ROOT}/English_word" \
    --xlsx          word.xlsx \
    --images_dir    word \
    --output_jsonl  "${RESULTS_ROOT}/English_word/predictions.jsonl" \
    --model         "${MODEL}" \
    --shot          1
