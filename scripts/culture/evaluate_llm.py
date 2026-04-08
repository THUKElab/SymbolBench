"""
evaluate_llm.py – LLM-as-Judge evaluation for the Emoji/Cultural domain.

For each prediction, the judge model receives the task description, the
ground-truth answer, and the model prediction, then outputs a structured
JSON verdict:  {"correct": 1|0, "reason": "..."}

Unlike exact-match, the LLM judge can handle:
  - Near-synonym answers (e.g. "打草惊蛇" vs "打草惊蛇。")
  - Minor spelling / punctuation differences
  - English idioms with slight paraphrasing

Statistics are reported overall and broken down by subset / task_type.

Usage:
    export OPENAI_API_KEY="sk-xxxx"
    python evaluate_llm.py \\
        --input   results/Chinese_idiom_4/predictions.jsonl \\
        --score   results/Chinese_idiom_4/llm_score.jsonl \\
        --metrics results/Chinese_idiom_4/llm_metrics.json \\
        --model   gpt-4.1
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    raise SystemExit("请先安装 openai 库: pip install openai")


# ── Judge prompts ─────────────────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = (
    "你是一个客观的多语言评测助手。"
    "你将收到一个"任务描述"、一个"标准答案"和一个"模型预测"，"
    "请判断该预测是否与标准答案在语义上等价或足够接近（忽略大小写、标点和轻微措辞差异）。"
    "评判要点：\n"
    "1) 对于中文成语：预测的成语是否与标准答案相同（允许忽略引号、书名号等标点）；\n"
    "2) 对于英文习语/单词：预测是否与标准答案在语义上等价（允许大小写、冠词差异）；\n"
    "3) 若预测包含正确答案但附带多余文字（如解释），视情况判断——若核心答案正确则为正确；\n"
    "4) 不要进行联想或补全，评判仅基于给定的三段文本；\n"
    '5) 只输出 JSON 对象：{"correct": 1或0, "reason": "不超过50字的理由"}'
)


def build_user_prompt(task_description: str, answer: str, prediction: str) -> str:
    return (
        f"任务描述：\n{task_description}\n\n"
        f"标准答案：\n{answer}\n\n"
        f"模型预测：\n{prediction}\n\n"
        "请判断该预测是否正确，只输出 JSON："
        '{"correct": 1或0, "reason": "..."}'
    )


# ── Task descriptions for each sub-dataset ───────────────────────────────────

TASK_DESCRIPTIONS: Dict[str, str] = {
    "chinese_idiom_4":     "给定一张 emoji 组合图，猜测其代表的四字中文成语。",
    "chinese_idiom_multi": "给定一张 emoji 组合图，猜测其代表的中文成语或惯用语（字数不限）。",
    "english_idiom":       "Given an emoji composite image, guess the English idiom or proverb it represents.",
    "english_word":        "Given an emoji image, guess the English word it represents.",
}


# ── OpenAI helpers ────────────────────────────────────────────────────────────

def build_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing environment variable OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_API_BASE", "")
    return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)


def robust_parse_json(s: str) -> Dict[str, Any]:
    try:
        return json.loads(s)
    except Exception:
        pass
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(s[start:end + 1])
        except Exception:
            pass
    return {
        "correct": 0,
        "reason": "无法解析 JSON",
        "error": {"type": "ParseError", "raw": s[:200]},
    }


def normalize_correct(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return 1 if int(val) == 1 else 0
    return 0


def call_judge(
    client: OpenAI,
    model: str,
    task_description: str,
    answer: str,
    prediction: str,
    max_retries: int = 5,
    initial_backoff: float = 1.0,
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user",   "content": build_user_prompt(task_description, answer, prediction)},
    ]
    backoff = initial_backoff
    last_err: Optional[Exception] = None

    # Pass 1: JSON mode
    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            content = (resp.choices[0].message.content or "").strip()
            parsed = robust_parse_json(content)
            parsed["correct"] = normalize_correct(parsed.get("correct"))
            parsed.setdefault("reason", "")
            return parsed
        except Exception as e:
            last_err = e
            time.sleep(backoff)
            backoff = min(backoff * 2, 10)

    # Pass 2: plain mode (fallback for APIs that don't support response_format)
    backoff = initial_backoff
    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=messages,
            )
            content = (resp.choices[0].message.content or "").strip()
            parsed = robust_parse_json(content)
            parsed["correct"] = normalize_correct(parsed.get("correct"))
            parsed.setdefault("reason", "")
            return parsed
        except Exception as e:
            last_err = e
            time.sleep(backoff)
            backoff = min(backoff * 2, 10)

    return {
        "correct": 0,
        "reason": "API 调用失败，计为错误",
        "error": {"type": type(last_err).__name__, "message": str(last_err)[:300]},
    }


# ── Stats helpers ─────────────────────────────────────────────────────────────

def update_stats(
    stats: Dict[str, Dict[str, int]],
    key: str,
    correct: int,
) -> None:
    if key not in stats:
        stats[key] = {"evaluated": 0, "correct": 0}
    stats[key]["evaluated"] += 1
    stats[key]["correct"] += correct


def finalize_stats(stats: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in stats.items():
        ev = v["evaluated"]
        co = v["correct"]
        out[k] = {
            "evaluated": ev,
            "correct":   co,
            "accuracy":  round(co / ev, 6) if ev else None,
        }
    return out


# ── IO helpers ────────────────────────────────────────────────────────────────

def load_total_lines(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def is_blank(s: Optional[str]) -> bool:
    return s is None or (isinstance(s, str) and s.strip() == "")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="LLM-as-Judge evaluation for the Emoji/Cultural domain"
    )
    parser.add_argument("--input",   required=True, help="Input predictions.jsonl path")
    parser.add_argument("--score",   required=True, help="Output per-sample score JSONL path")
    parser.add_argument("--metrics", required=True, help="Output aggregated metrics JSON path")
    parser.add_argument(
        "--model",
        default=os.environ.get("JUDGE_MODEL", "gpt-4.1"),
        help="Judge model name (default: gpt-4.1, or env JUDGE_MODEL)",
    )
    parser.add_argument("--max_retries", type=int, default=5)
    args = parser.parse_args()

    client = build_client()

    total_lines = load_total_lines(args.input)

    total       = 0
    skipped     = 0
    evaluated   = 0
    correct_sum = 0
    api_failed  = 0

    by_subset:    Dict[str, Dict[str, int]] = {}
    by_task_type: Dict[str, Dict[str, int]] = {}

    os.makedirs(os.path.dirname(os.path.abspath(args.score)), exist_ok=True)
    score_f = open(args.score, "w", encoding="utf-8", buffering=1)

    with open(args.input, "r", encoding="utf-8") as fin, \
         tqdm(total=total_lines, desc="LLM Judging") as pbar:

        for raw in fin:
            pbar.update(1)
            line = raw.strip()
            if not line:
                continue
            total += 1

            try:
                item = json.loads(line)
            except Exception:
                skipped += 1
                continue

            prediction = item.get("prediction", None)
            if is_blank(prediction) or str(prediction).startswith("__ERROR__"):
                skipped += 1
                continue

            answer     = item.get("answer", "")
            task_type  = str(item.get("task_type", ""))
            subset     = str(item.get("subset", task_type))
            task_desc  = TASK_DESCRIPTIONS.get(task_type, task_type)

            judge = call_judge(
                client,
                args.model,
                task_desc,
                answer,
                str(prediction),
                max_retries=args.max_retries,
            )

            out_item = dict(item)
            out_item["llm_judge"] = judge

            score_f.write(json.dumps(out_item, ensure_ascii=False) + "\n")
            score_f.flush()
            try:
                os.fsync(score_f.fileno())
            except Exception:
                pass

            evaluated   += 1
            c            = judge.get("correct", 0)
            correct_sum += c
            if "error" in judge:
                api_failed += 1

            update_stats(by_subset,    subset,    c)
            update_stats(by_task_type, task_type, c)

            pbar.set_postfix(
                evaluated=evaluated,
                acc=f"{correct_sum/evaluated:.3f}" if evaluated else "N/A",
                skipped=skipped,
                failed=api_failed,
            )

    score_f.close()

    metrics: Dict[str, Any] = {
        "total":                    total,
        "skipped":                  skipped,
        "evaluated":                evaluated,
        "correct":                  correct_sum,
        "accuracy":                 round(correct_sum / evaluated, 6) if evaluated else None,
        "api_failed":               api_failed,
        "by_subset":                finalize_stats(by_subset),
        "by_task_type":             finalize_stats(by_task_type),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.metrics)), exist_ok=True)
    with open(args.metrics, "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, ensure_ascii=False, indent=2)

    print("\n完成。")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
