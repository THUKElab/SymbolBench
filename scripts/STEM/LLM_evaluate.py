"""
LLM_evaluate.py – LLM-as-Judge evaluation for Math/Physics/Chemistry tasks.

The script stratified-samples up to 300 entries (≤100 per level×task_type bucket),
sends each (reference_answer, model_answer) pair to a judge model, and outputs
accuracy statistics broken down by level and task_type.

Usage:
    export OPENAI_API_KEY="sk-xxxx"
    python LLM_evaluate.py \
        --input    results/predictions.jsonl \
        --output   results/llm_judge.jsonl \
        --result   results/results.json \
        --model    gpt-4o
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict

import requests
from tqdm import tqdm

JUDGE_INSTRUCTION = (
    "请根据参考答案判断预测的答案是否正确，不需要考虑单位、格式等是否一致，"
    "只看数学含义是否正确。只输出 'True' 或 'False'。"
)


def build_api_url_and_headers(api_base: str, api_key: str):
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    return url, headers


def judge_answer(api_url: str, headers: dict, model: str,
                 reference: str, prediction: str,
                 max_tokens: int = 64, temperature: float = 0.0) -> str:
    prompt = f"参考答案：{reference}\n预测答案：{prediction}"
    response = requests.post(api_url, headers=headers, json={
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_INSTRUCTION},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    })
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"].strip()
    return f"ERROR:{response.status_code}"


def stratified_sample(input_data: list, per_bucket: int = 100, total_cap: int = 300) -> list:
    bucket = defaultdict(list)
    for item in input_data:
        key = (item.get("level", "?"), item.get("task_type", "?"))
        bucket[key].append(item)

    sampled = []
    for items in bucket.values():
        sampled.extend(random.sample(items, min(per_bucket, len(items))))

    if len(sampled) > total_cap:
        sampled = random.sample(sampled, total_cap)
    elif len(sampled) < total_cap:
        print(
            f"Warning: Only {len(sampled)} samples available (requested {total_cap}). "
            "Proceeding with all available samples.",
            file=sys.stderr,
        )
    return sampled


def main():
    parser = argparse.ArgumentParser(description="LLM-as-Judge for math/physics/chemistry tasks")
    parser.add_argument("--input",  required=True, help="Input predictions JSONL path")
    parser.add_argument("--output", required=True, help="Output judgements JSONL path")
    parser.add_argument("--result", required=True, help="Output results JSON path")
    parser.add_argument("--model",  default="gpt-4o", help="Judge model name")
    parser.add_argument("--per_bucket", type=int, default=100,
                        help="Max samples per (level, task_type) bucket (default: 100)")
    parser.add_argument("--total_cap",  type=int, default=300,
                        help="Total sample cap across all buckets (default: 300)")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)
    api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    api_url, headers = build_api_url_and_headers(api_base, api_key)

    with open(args.input, "r", encoding="utf-8") as f:
        lines = f.readlines()
    input_data = [json.loads(line) for line in lines if line.strip()]

    sampled_data = stratified_sample(input_data, args.per_bucket, args.total_cap)

    total_correct = 0
    level_correct: dict = defaultdict(int)
    task_correct:  dict = defaultdict(int)
    level_count:   dict = defaultdict(int)
    task_count:    dict = defaultdict(int)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        for idx, item in enumerate(tqdm(sampled_data, desc="Judging", unit="item")):
            qa_item = item["QA_pair"][0] if item.get("QA_pair") else {}
            reference = qa_item.get("answer_zh", "")
            prediction = item.get("model_answer", "")

            judgement = judge_answer(api_url, headers, args.model, reference, prediction)

            output_entry = {
                "question": item.get("QA_pair"),
                "answer":   reference,
                "prediction": prediction,
                "level":    item.get("level"),
                "task_type": item.get("task_type"),
                "judgement": judgement,
            }
            f.write(json.dumps(output_entry, ensure_ascii=False) + "\n")
            f.flush()

            correct = judgement.lower() == "true"
            total_correct += correct
            level_correct[item["level"]] += correct
            task_correct[item["task_type"]] += correct
            level_count[item["level"]] += 1
            task_count[item["task_type"]] += 1

            if (idx + 1) % 10 == 0:
                print(f"[{idx + 1}/{len(sampled_data)}] Running accuracy: {total_correct / (idx + 1):.4f}")

    final_results = {
        "overall_accuracy": total_correct / len(sampled_data) if sampled_data else 0,
        "level_accuracies": {
            lv: level_correct[lv] / level_count[lv] for lv in level_correct
        },
        "task_accuracies": {
            t: task_correct[t] / task_count[t] for t in task_correct
        },
    }

    with open(args.result, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=4)

    print(f"\nDone. Judgements: {args.output} | Results: {args.result}")
    print(json.dumps(final_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
