"""
infer.py – Batch inference for the Emoji / Cultural domain.

Supports all four sub-datasets:
  - Chinese_idiom_4   : 4-character Chinese idioms  (chengyu.xlsx)
  - Chinese_idiom_multi: variable-length Chinese idioms (chengyu_fei4.xlsx)
  - English_idiom     : English idioms              (idiom.xlsx)
  - English_word      : English words               (word.xlsx)

Each sub-dataset has:
  - An .xlsx metadata file: columns are [image_filename, (emoji_str), answer]
  - An image directory with the corresponding .jpg files

The script reads the xlsx, builds a structured dataset, runs few-shot multimodal
inference via an OpenAI-compatible API (1-shot: one example image + answer),
and writes predictions to a JSONL file.

Output JSONL schema (one object per line):
  {
    "image_id":   "1.jpg",
    "subset":     "Chinese_idiom_4",
    "task_type":  "chinese_idiom_4",
    "answer":     "圭角不露",
    "question":   "<prompt sent to model>",
    "prediction": "<model output>"
  }

Usage:
    export OPENAI_API_KEY="sk-xxxx"
    # optional proxy:
    export OPENAI_API_BASE="https://your-proxy/v1"

    python infer.py \\
        --subset        Chinese_idiom_4 \\
        --data_dir      ../../data/表情/data/Chinese_idiom_4 \\
        --xlsx          chengyu.xlsx \\
        --images_dir    chengyu_4 \\
        --output_jsonl  results/Chinese_idiom_4/predictions.jsonl \\
        --model         gpt-4o \\
        --shot          1
"""

import argparse
import base64
import json
import os
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
import random
from typing import List, Dict, Any, Optional

from tqdm import tqdm
from openai import OpenAI


# ── Prompt templates per subset ─────────────────────────────────────────────

PROMPTS: Dict[str, Dict[str, str]] = {
    "chinese_idiom_4": {
        "system": "你是一位熟悉中文成语的语言专家。",
        "question": (
            "图中展示了一组表情符号（emoji），它们共同代表一个四字中文成语。"
            "请仔细观察图像，猜出对应的四字成语，只输出成语本身，不要添加任何解释。"
        ),
        "example_prefix": "以下是一个示例：",
        "example_suffix_template": "该图对应的成语是：{answer}",
        "answer_prefix": "该图对应的成语是：",
    },
    "chinese_idiom_multi": {
        "system": "你是一位熟悉中文成语和惯用语的语言专家。",
        "question": (
            "图中展示了一组表情符号（emoji），它们共同代表一个中文成语或惯用语（字数不限）。"
            "请仔细观察图像，猜出对应的成语或惯用语，只输出答案本身，不要添加任何解释。"
        ),
        "example_prefix": "以下是一个示例：",
        "example_suffix_template": "该图对应的成语/惯用语是：{answer}",
        "answer_prefix": "该图对应的成语/惯用语是：",
    },
    "english_idiom": {
        "system": "You are an expert in English idioms and proverbs.",
        "question": (
            "The image shows a sequence of emojis that represent an English idiom or proverb. "
            "Look at the image carefully and guess the corresponding idiom or proverb. "
            "Output only the idiom itself, without any explanation."
        ),
        "example_prefix": "Here is an example:",
        "example_suffix_template": "The idiom is: {answer}",
        "answer_prefix": "The idiom is: ",
    },
    "english_word": {
        "system": "You are an expert at decoding emoji representations of English words.",
        "question": (
            "The image shows one or more emojis that represent an English word. "
            "Look at the image carefully and guess the word. "
            "Output only the word itself, without any explanation."
        ),
        "example_prefix": "Here is an example:",
        "example_suffix_template": "The word is: {answer}",
        "answer_prefix": "The word is: ",
    },
}

SUBSET_TASK_TYPE: Dict[str, str] = {
    "Chinese_idiom_4":     "chinese_idiom_4",
    "Chinese_idiom_multi": "chinese_idiom_multi",
    "English_idiom":       "english_idiom",
    "English_word":        "english_word",
}


# ── xlsx reader (no openpyxl dependency) ────────────────────────────────────

def read_xlsx(path: str) -> List[List[str]]:
    """Read the first sheet of an .xlsx file without openpyxl."""
    rows = []
    with zipfile.ZipFile(path) as z:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            tree = ET.parse(z.open("xl/sharedStrings.xml"))
            ns = {"ns": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in tree.findall(".//ns:si", ns):
                t_nodes = si.findall(".//ns:t", ns)
                shared.append("".join(t.text or "" for t in t_nodes))

        sheet_names = sorted(
            n for n in z.namelist() if n.startswith("xl/worksheets/sheet")
        )
        tree = ET.parse(z.open(sheet_names[0]))
        ns = {"ns": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for row in tree.findall(".//ns:row", ns):
            r = []
            for c in row.findall("ns:c", ns):
                t = c.get("t", "")
                v_node = c.find("ns:v", ns)
                if v_node is None:
                    r.append("")
                elif t == "s":
                    r.append(shared[int(v_node.text)])
                else:
                    r.append(v_node.text or "")
            rows.append(r)
    return rows


def load_dataset_from_xlsx(xlsx_path: str, images_dir: str, subset: str) -> List[Dict[str, Any]]:
    """
    Parse xlsx into a list of dataset items.

    xlsx column layout (inferred from actual files):
      Chinese_idiom_4    : [image_id, emoji_str, answer]
      Chinese_idiom_multi: [image_id, emoji_str, answer]
      English_idiom      : [image_id, answer, (extra)]
      English_word       : [image_id, category, answer]
    """
    rows = read_xlsx(xlsx_path)
    task_type = SUBSET_TASK_TYPE.get(subset, subset.lower())

    items = []
    # The first row of English_idiom has no header – it is a real data row.
    # Chinese files have a dummy "Column1" header row; skip it.
    start = 1 if (rows and rows[0] and rows[0][0].lower().startswith("column")) else 0

    for row in rows[start:]:
        if not row or not row[0].strip():
            continue
        image_id = row[0].strip()

        # Determine answer column based on subset
        if subset in ("Chinese_idiom_4", "Chinese_idiom_multi"):
            # [image_id, emoji_str, answer]
            answer = row[2].strip() if len(row) > 2 else ""
        elif subset == "English_word":
            # [image_id, category, answer]
            answer = row[2].strip() if len(row) > 2 else ""
        else:
            # English_idiom: [image_id, answer, ...]
            answer = row[1].strip() if len(row) > 1 else ""

        image_path = os.path.join(images_dir, image_id)
        if not os.path.isfile(image_path):
            continue  # skip missing images silently

        items.append({
            "image_id":  image_id,
            "subset":    subset,
            "task_type": task_type,
            "answer":    answer,
            "image_path": image_path,
        })
    return items


# ── image utilities ──────────────────────────────────────────────────────────

def guess_mime(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "webp": "image/webp", "gif": "image/gif"}.get(ext.lstrip("."), "image/jpeg")


def image_to_data_url(path: str) -> str:
    mime = guess_mime(path)
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


# ── OpenAI call ──────────────────────────────────────────────────────────────

def build_messages(
    task_type: str,
    target_data_url: str,
    shot: int,
    examples: List[Dict[str, Any]],
) -> List[Dict]:
    """Build the message list for one inference call."""
    cfg = PROMPTS[task_type]

    content: List[Dict] = []

    # Few-shot examples (prepended before the question)
    if shot > 0 and examples:
        content.append({"type": "text", "text": cfg["example_prefix"]})
        for ex in examples[:shot]:
            ex_url = image_to_data_url(ex["image_path"])
            content.append({"type": "image_url", "image_url": {"url": ex_url}})
            content.append({
                "type": "text",
                "text": cfg["example_suffix_template"].format(answer=ex["answer"]),
            })
        content.append({"type": "text", "text": "---"})

    # The actual question
    content.append({"type": "text", "text": cfg["question"]})
    content.append({"type": "image_url", "image_url": {"url": target_data_url}})

    return [
        {"role": "system", "content": cfg["system"]},
        {"role": "user", "content": content},
    ]


def call_api(
    client: OpenAI,
    model: str,
    messages: List[Dict],
    max_tokens: int = 100,
    temperature: float = 0.0,
    max_retries: int = 5,
) -> str:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=messages,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** (attempt - 1), 16))
    return f"__ERROR__: {repr(last_err)}"


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Batch inference for Emoji/Cultural domain (all sub-datasets)"
    )
    parser.add_argument(
        "--subset", required=True,
        choices=["Chinese_idiom_4", "Chinese_idiom_multi", "English_idiom", "English_word"],
        help="Which sub-dataset to evaluate",
    )
    parser.add_argument(
        "--data_dir", required=True,
        help="Root directory of the sub-dataset (containing the xlsx and image folder)",
    )
    parser.add_argument(
        "--xlsx", required=True,
        help="Filename of the xlsx metadata file (relative to data_dir)",
    )
    parser.add_argument(
        "--images_dir", required=True,
        help="Name of the image sub-directory (relative to data_dir)",
    )
    parser.add_argument(
        "--output_jsonl", required=True,
        help="Output JSONL path for predictions",
    )
    parser.add_argument("--model",        default="gpt-4o", help="Model name")
    parser.add_argument("--temperature",  type=float, default=0.0)
    parser.add_argument("--max_tokens",   type=int,   default=100)
    parser.add_argument("--max_retries",  type=int,   default=5)
    parser.add_argument(
        "--shot", type=int, default=1,
        help="Number of few-shot examples to prepend (0 = zero-shot). Default: 1",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for example selection",
    )
    args = parser.parse_args()

    # ── API client ──
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)
    base_url = os.getenv("OPENAI_API_BASE", "")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    # ── Load data ──
    xlsx_path   = os.path.join(args.data_dir, args.xlsx)
    images_path = os.path.join(args.data_dir, args.images_dir)
    dataset = load_dataset_from_xlsx(xlsx_path, images_path, args.subset)

    if not dataset:
        print(f"Error: No valid items found in {xlsx_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(dataset)} items from [{args.subset}].")

    task_type = SUBSET_TASK_TYPE[args.subset]

    # ── Prepare few-shot example pool ──
    rng = random.Random(args.seed)
    example_pool = dataset[:]  # will exclude current item when sampling

    # ── Output directory ──
    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)

    # ── Inference loop ──
    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for item in tqdm(dataset, desc=f"Inferring [{args.subset}]", unit="img"):
            image_path = item["image_path"]
            answer     = item["answer"]

            # Select few-shot examples (exclude current item)
            candidates = [e for e in example_pool if e["image_id"] != item["image_id"]]
            examples   = rng.sample(candidates, min(args.shot, len(candidates)))

            try:
                target_url = image_to_data_url(image_path)
                messages   = build_messages(task_type, target_url, args.shot, examples)
                prediction = call_api(
                    client,
                    args.model,
                    messages,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    max_retries=args.max_retries,
                )
            except Exception as e:
                prediction = f"__ERROR__: {repr(e)}"

            out = {
                "image_id":   item["image_id"],
                "subset":     item["subset"],
                "task_type":  item["task_type"],
                "answer":     answer,
                "question":   PROMPTS[task_type]["question"],
                "prediction": prediction,
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()

    print(f"Done. Predictions saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
