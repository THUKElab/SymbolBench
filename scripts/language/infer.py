import os
import sys
import json
import base64
import time
import argparse
import random
from typing import List, Dict
from tqdm import tqdm
from openai import OpenAI

# API Key 和 Base URL 均从环境变量读取
# 设置方法：export OPENAI_API_KEY="sk-xxxx"
#           export OPENAI_API_BASE="https://your-proxy/v1"  （使用代理时设置）
API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_API_BASE", "")

# 采样数量
SAMPLE_SIZE = 700

def load_dataset(input_json: str) -> List[Dict]:
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be an array of samples.")
    return data

def guess_mime_from_ext(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".bmp":
        return "image/bmp"
    if ext == ".gif":
        return "image/gif"
    return "image/jpeg"

def image_to_data_url(image_path: str) -> str:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    mime = guess_mime_from_ext(image_path)
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def call_gpt_multimodal(client: OpenAI, model: str, question_zh: str, image_data_url: str,
                        temperature: float = 0.0, max_retries: int = 5) -> str:
    """
    仅输入图像与中文问题，返回模型输出文本。
    """
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question_zh},
                            {"type": "image_url", "image_url": {"url": image_data_url}},
                        ],
                    }
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            return text
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** (attempt - 1), 16))
    return f"__ERROR__: {repr(last_err)}"

def main():
    parser = argparse.ArgumentParser(description="Run multimodal inference via proxy and write predictions.jsonl")
    parser.add_argument("--input_json", type=str, required=True, help="Path to dataset JSON (array)")
    parser.add_argument("--images_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--output_jsonl", type=str, default="predictions.jsonl", help="Output JSONL path")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="Model name (e.g., gpt-4o, gpt-4o-mini)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature")
    parser.add_argument("--max_retries", type=int, default=5, help="Max retries per request")
    args = parser.parse_args()

    if not API_KEY:
        print("Error: OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)

    # 若未设置代理 BASE_URL，则使用官方 OpenAI 端点
    if BASE_URL:
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    else:
        client = OpenAI(api_key=API_KEY)

    data = load_dataset(args.input_json)

    # 随机采样 SAMPLE_SIZE 条索引用于调用 API，仅输出这些采样样本
    n = len(data)
    k = min(SAMPLE_SIZE, n)
    sampled_indices = sorted(random.sample(range(n), k))
    print(f"Total samples: {n}. Will call API for and output: {k} samples.")

    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for idx in tqdm(sampled_indices, desc="Running inference (sampled only)", unit="sample"):
            item = data[idx]
            image_id = item.get("image_id")
            question_zh = item.get("question_zh", "")

            if not image_id or not question_zh:
                pred = "__ERROR__: missing image_id or question_zh"
            else:
                image_path = os.path.join(args.images_dir, image_id)
                try:
                    data_url = image_to_data_url(image_path)
                    pred = call_gpt_multimodal(
                        client=client,
                        model=args.model,
                        question_zh=question_zh,
                        image_data_url=data_url,
                        temperature=args.temperature,
                        max_retries=args.max_retries,
                    )
                except Exception as e:
                    pred = f"__ERROR__: {repr(e)}"

            out_obj = dict(item)
            out_obj["prediction"] = pred

            line = json.dumps(out_obj, ensure_ascii=False)
            fout.write(line + "\n")
            fout.flush()
            os.fsync(fout.fileno())

    print(f"Done. Predictions written to: {args.output_jsonl}")

if __name__ == "__main__":
    main()