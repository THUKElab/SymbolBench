#!/usr/bin/env bash
# evaluate.sh – Run both rule-based and LLM-as-Judge evaluation
#               for all four Emoji/Cultural sub-datasets.
#
# Prerequisites:
#   export OPENAI_API_KEY="sk-xxxx"
#   Run infer.sh first to produce predictions.jsonl files.

set -e

JUDGE_MODEL="gpt-4.1"
RESULTS_ROOT="results"

for SUBSET in Chinese_idiom_4 Chinese_idiom_multi English_idiom English_word; do
    PRED="${RESULTS_ROOT}/${SUBSET}/predictions.jsonl"

    if [ ! -f "${PRED}" ]; then
        echo "Skipping ${SUBSET}: ${PRED} not found."
        continue
    fi

    echo "===== ${SUBSET} ====="

    # ── Rule-based exact match ──────────────────────────────────────────────
    python evaluate_metric.py \
        --input   "${PRED}" \
        --score   "${RESULTS_ROOT}/${SUBSET}/score.jsonl" \
        --metrics "${RESULTS_ROOT}/${SUBSET}/metrics.json"

    # ── LLM-as-Judge ───────────────────────────────────────────────────────
    python evaluate_llm.py \
        --input   "${PRED}" \
        --score   "${RESULTS_ROOT}/${SUBSET}/llm_score.jsonl" \
        --metrics "${RESULTS_ROOT}/${SUBSET}/llm_metrics.json" \
        --model   "${JUDGE_MODEL}"

    echo ""
done
