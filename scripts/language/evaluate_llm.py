import os
import json
import time
import argparse
from typing import Dict, Any, Optional
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    raise SystemExit("请先安装依赖: pip install openai tqdm")

def load_total_lines(path: str) -> int:
    total = 0
    with open(path, "r", encoding="utf-8") as f:
        for _ in f:
            total += 1
    return total

def is_blank(s: Optional[str]) -> bool:
    return s is None or (isinstance(s, str) and s.strip() == "")

def build_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "sk-xxxxx")
    if not api_key:
        raise RuntimeError("缺少环境变量 OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_API_BASE", "")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)

JUDGE_SYSTEM_PROMPT = (
    "你是一个客观的评测助手。"
    "请根据题目的要求，对比“标准答案”和“模型预测”，判断该预测是否正确。"
    "评判要点："
    "1) 依据题目指示（question_zh）判定是否满足输出格式与内容的要求；"
    "2) 若题目允许多种表达，需判断预测与标准答案在满足指令的前提下是否等价；"
    "3) 不要进行任何校正或联想，评判仅基于给定的三段文本；"
    '4) 只输出JSON对象：{"correct": 1或0, "reason": "不超过80字的中文理由"}'
)

def build_user_prompt(question_zh: str, answer: str, prediction: str) -> str:
    return (
        f"题目（question_zh）：\n{question_zh}\n\n"
        f"标准答案（answer）：\n{answer}\n\n"
        f"模型预测（prediction）：\n{prediction}\n\n"
        "请判断该预测是否正确，并严格按JSON格式输出："
        '{"correct": 1或0, "reason": "不超过50字的中文理由"}'
    )

def robust_parse_json(s: str) -> Dict[str, Any]:
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(s[start:end + 1])
        except Exception:
            pass
    return {"correct": 0, "reason": "无法解析评测JSON", "error": {"type": "ParseError", "message": s[:200]}}

def normalize_correct(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return 1 if int(val) == 1 else 0
    return 0

def call_judge_api(client: OpenAI, model: str, question_zh: str, answer: str, prediction: str,
                   max_retries: int = 5, initial_backoff: float = 1.0) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question_zh, answer, prediction)},
    ]

    backoff = initial_backoff
    last_err = None

    # 尝试1：JSON模式
    for attempt in range(max_retries):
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
            if "reason" not in parsed:
                parsed["reason"] = ""
            return parsed
        except Exception as e:
            last_err = e
            time.sleep(backoff)
            backoff = min(backoff * 2, 10)

    # 尝试2：普通模式（部分兼容服务不支持 response_format）
    backoff = initial_backoff
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=messages,
            )
            content = (resp.choices[0].message.content or "").strip()
            parsed = robust_parse_json(content)
            parsed["correct"] = normalize_correct(parsed.get("correct"))
            if "reason" not in parsed:
                parsed["reason"] = ""
            return parsed
        except Exception as e:
            last_err = e
            time.sleep(backoff)
            backoff = min(backoff * 2, 10)

    # 失败：不跳过，写入错误结果
    return {
        "correct": 0,
        "reason": "API失败，计为错误",
        "error": {"type": type(last_err).__name__, "message": str(last_err)[:300]},
    }

def update_group_stats(group: Dict[str, Dict[str, int]], key: str, correct: int):
    if key not in group:
        group[key] = {"evaluated": 0, "correct": 0}
    group[key]["evaluated"] += 1
    group[key]["correct"] += int(correct == 1)

def compute_metrics(total: int, skipped_empty: int, evaluated: int, correct: int,
                    api_failed: int,
                    by_level: Dict[str, Dict[str, int]],
                    by_task: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    def with_acc(d: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
        out = {}
        for k, v in d.items():
            ev = v.get("evaluated", 0)
            co = v.get("correct", 0)
            out[k] = {
                "evaluated": ev,
                "correct": co,
                "accuracy": round(co / ev, 6) if ev > 0 else None
            }
        return out

    metrics = {
        "total": total,
        "skipped_empty_prediction": skipped_empty,
        "evaluated": evaluated,
        "correct": correct,
        "accuracy": round(correct / evaluated, 6) if evaluated > 0 else None,
        "api_failed": api_failed,
        "by_level": with_acc(by_level),
        "by_task_type": with_acc(by_task),
    }
    return metrics

def main():
    parser = argparse.ArgumentParser(description="LLM自动评测并统计指标")
    parser.add_argument("--input", required=True, help="输入 prediction.jsonl 路径")
    parser.add_argument("--score", required=True, help="输出 score.jsonl 路径")
    parser.add_argument("--metrics", required=True, help="输出 metrics.json 路径")
    parser.add_argument("--model", default=os.environ.get("MODEL", "gpt-4.1"), help="评测用模型名")
    args = parser.parse_args()

    input_path = args.input
    score_path = args.score
    metrics_path = args.metrics
    model = args.model

    client = build_client()

    total_lines = load_total_lines(input_path)

    # 统计器
    total = 0
    skipped_empty = 0
    evaluated = 0
    correct = 0
    api_failed = 0
    by_level: Dict[str, Dict[str, int]] = {}
    by_task: Dict[str, Dict[str, int]] = {}

    # 打开输出文件（行缓冲），并确保边写入可见
    print(f"Scores will be written to: {os.path.abspath(score_path)}")
    score_f = open(score_path, "w", encoding="utf-8", buffering=1)

    with open(input_path, "r", encoding="utf-8") as f, tqdm(total=total_lines, desc="Evaluating") as pbar:
        for raw in f:
            pbar.update(1)
            line = raw.strip()
            if not line:
                continue
            total += 1

            try:
                item = json.loads(line)
            except Exception:
                # 输入行解析失败，不计入 evaluated
                skipped_empty += 1
                pbar.set_postfix(evaluated=evaluated, written=evaluated, skipped=skipped_empty, api_failed=api_failed)
                continue

            prediction = item.get("prediction", None)

            # 仅当 prediction 缺失或为空时跳过
            if is_blank(prediction):
                skipped_empty += 1
                pbar.set_postfix(evaluated=evaluated, written=evaluated, skipped=skipped_empty, api_failed=api_failed)
                continue

            question_zh = item.get("question_zh", "")
            answer = item.get("answer", "")

            # 调用评测（失败也会返回结果，不跳过）
            judge = call_judge_api(
                client=client,
                model=model,
                question_zh=question_zh,
                answer=answer,
                prediction=str(prediction),
            )

            out_item = dict(item)
            out_item["correct"] = judge

            # 边评测边写入
            score_f.write(json.dumps(out_item, ensure_ascii=False) + "\n")
            score_f.flush()
            try:
                os.fsync(score_f.fileno())
            except Exception:
                pass

            evaluated += 1
            c = 1 if judge.get("correct") == 1 else 0
            correct += c
            if "error" in judge:
                api_failed += 1

            lvl = str(item.get("level", ""))
            ttype = str(item.get("task_type", ""))
            update_group_stats(by_level, lvl, c)
            update_group_stats(by_task, ttype, c)

            pbar.set_postfix(evaluated=evaluated, written=evaluated, skipped=skipped_empty, api_failed=api_failed)

    score_f.close()

    # 写入指标
    metrics = compute_metrics(total, skipped_empty, evaluated, correct, api_failed, by_level, by_task)
    with open(metrics_path, "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, ensure_ascii=False, indent=2)

    print("完成。")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()