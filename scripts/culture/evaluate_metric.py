"""
evaluate_metric.py – Rule-based exact-match evaluation for the Emoji/Cultural domain.

Reads predictions.jsonl produced by infer.py and computes:
  - Exact Match (EM): strict character-level equality after normalization
  - Normalized EM  : case-folded, punctuation-stripped equality (for English subsets)

Statistics are reported overall and broken down by subset / task_type.

Usage:
    python evaluate_metric.py \\
        --input   results/Chinese_idiom_4/predictions.jsonl \\
        --score   results/Chinese_idiom_4/score.jsonl \\
        --metrics results/Chinese_idiom_4/metrics.json
"""

import argparse
import json
import os
import re
import string
from collections import defaultdict
from typing import Dict, List, Any


# ── Text normalization ────────────────────────────────────────────────────────

def normalize_zh(s: str) -> str:
    """Strip whitespace and Chinese / ASCII punctuation."""
    s = s.strip()
    # Remove ASCII punctuation and whitespace
    s = re.sub(r"[\s" + re.escape(string.punctuation) + r"]+", "", s)
    # Remove common Chinese punctuation
    s = re.sub(r"[。？！，、；：""''（）《》〈〉……——【】「」『』·～]", "", s)
    return s


def normalize_en(s: str) -> str:
    """Lowercase, strip punctuation and extra whitespace."""
    s = s.strip().lower()
    s = re.sub(r"[" + re.escape(string.punctuation) + r"]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize(s: str, task_type: str) -> str:
    if task_type in ("english_idiom", "english_word"):
        return normalize_en(s)
    return normalize_zh(s)


# ── Answer extraction ─────────────────────────────────────────────────────────

# Some models may include a preamble like "The idiom is: ..." or "该成语是：..."
# These patterns try to strip common prefixes before comparing.
PRED_PREFIX_PATTERNS = [
    r"^(the idiom is\s*[:\-–—]?\s*)",
    r"^(the word is\s*[:\-–—]?\s*)",
    r"^(该图对应的成语是\s*[：:\-–—]?\s*)",
    r"^(该图对应的成语/惯用语是\s*[：:\-–—]?\s*)",
    r"^(答案是\s*[：:\-–—]?\s*)",
    r"^(answer\s*[:\-–—]?\s*)",
]


def clean_prediction(pred: str, task_type: str) -> str:
    """Strip common response prefixes; return the core answer string."""
    pred = pred.strip()
    flags = re.IGNORECASE
    for pat in PRED_PREFIX_PATTERNS:
        pred = re.sub(pat, "", pred, flags=flags).strip()
    # Take only the first line (models sometimes add explanations after a newline)
    pred = pred.split("\n")[0].strip()
    return pred


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_em(answer: str, prediction: str, task_type: str) -> Dict[str, Any]:
    ans_raw  = normalize(answer, task_type)
    pred_raw = normalize(clean_prediction(prediction, task_type), task_type)
    em_strict = int(ans_raw == pred_raw)

    # Also try a "contains" match for longer English idioms where the model
    # may output the full sentence with minor additions.
    em_contains = int(
        ans_raw in pred_raw or pred_raw in ans_raw
    ) if task_type in ("english_idiom",) else em_strict

    return {
        "exact_match":    em_strict,
        "contains_match": em_contains,
        "answer_norm":    ans_raw,
        "pred_norm":      pred_raw,
    }


# ── IO helpers ────────────────────────────────────────────────────────────────

def read_jsonl(path: str) -> List[Dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return items


def write_jsonl(path: str, items: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Rule-based exact-match evaluation for the Emoji/Cultural domain"
    )
    parser.add_argument("--input",   required=True, help="Input predictions.jsonl path")
    parser.add_argument("--score",   required=True, help="Output per-sample score JSONL path")
    parser.add_argument("--metrics", required=True, help="Output aggregated metrics JSON path")
    args = parser.parse_args()

    data = read_jsonl(args.input)

    scored: List[Dict] = []
    skipped = 0

    # Collectors: overall + per-subset
    collector: Dict[str, Dict[str, List]] = defaultdict(lambda: defaultdict(list))

    for item in data:
        pred = item.get("prediction", None)
        if pred is None or str(pred).strip() == "" or str(pred).startswith("__ERROR__"):
            skipped += 1
            continue

        answer    = item.get("answer", "").strip()
        task_type = str(item.get("task_type", "")).strip()
        subset    = str(item.get("subset", task_type))

        metric = compute_em(answer, str(pred), task_type)

        # Collect into overall + per-subset buckets
        for group in ("overall", subset, task_type):
            collector[group]["exact_match"].append(metric["exact_match"])
            collector[group]["contains_match"].append(metric["contains_match"])

        entry = dict(item)
        entry["judgement"] = metric
        scored.append(entry)

    # Write per-sample scores
    os.makedirs(os.path.dirname(os.path.abspath(args.score)), exist_ok=True)
    write_jsonl(args.score, scored)

    # Aggregate
    summary: Dict[str, Any] = {}
    for group, metrics in collector.items():
        n = len(metrics["exact_match"])
        summary[group] = {
            "count":          n,
            "exact_match":    round(sum(metrics["exact_match"])   / n, 4) if n else 0,
            "contains_match": round(sum(metrics["contains_match"])/ n, 4) if n else 0,
        }
    summary["skipped_samples"] = skipped

    os.makedirs(os.path.dirname(os.path.abspath(args.metrics)), exist_ok=True)
    with open(args.metrics, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Evaluated {len(scored)} samples, skipped {skipped}.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
