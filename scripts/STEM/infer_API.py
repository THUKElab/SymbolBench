"""
GPT_API.py – GPT-4o inference for the Math/Physics/Chemistry domain.

Usage:
    export OPENAI_API_KEY="sk-xxxx"
    python GPT_API.py \
        --input_json  ../data/数学/math_data/adjusted_multimath_symbol.json \
        --images_dir  images \
        --output_jsonl results/gpt-4o/predictions.jsonl \
        --language zh \
        --model gpt-4o

API base URL can be overridden via the OPENAI_API_BASE environment variable
(useful when using a third-party proxy endpoint).
"""

import argparse
import base64
import json
import os
import sys

import requests
from tqdm import tqdm

# ── Prompt templates ────────────────────────────────────────────────────────
SYSTEM_PROMPT_ZH = "你正在执行多模态复杂符号理解任务，请一步步思考"
SYSTEM_PROMPT_EN = "You are performing a multimodal complex symbol understanding task. Please think step by step"

PROMPT_TEMPLATE_ZH = "请仔细分析图像并一步步思考题目内容，{condition}，{question}，最终答案放在\\boxed{{}}中。"
PROMPT_TEMPLATE_EN = "Please analyze the image and Question step by step : {condition}, {question}, put your final answer with \\boxed{{}}."


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def run_inference(input_data, images_dir: str, output_file: str,
                  api_url: str, headers: dict, language: str, model: str,
                  max_tokens: int = 2048, temperature: float = 0.7):
    with open(output_file, "a", encoding="utf-8") as f:
        for item in tqdm(input_data, desc="Processing items", unit="item"):
            image_id = item.get("image_id")
            if not image_id:
                print(f"Warning: No image_id found, skipping item.")
                continue

            image_path = os.path.join(images_dir, image_id)
            if not os.path.exists(image_path):
                print(f"Warning: Image not found: {image_path}")
                continue

            base64_image = encode_image(image_path)

            for qa_pair in item.get("QA_pair", []):
                if language == "zh":
                    question = qa_pair.get("question_zh", "")
                    condition = qa_pair.get("condition_zh", "")
                    system_prompt = SYSTEM_PROMPT_ZH
                    prompt_template = PROMPT_TEMPLATE_ZH
                else:
                    question = qa_pair.get("question_en", "")
                    condition = qa_pair.get("condition_en", "")
                    system_prompt = SYSTEM_PROMPT_EN
                    prompt_template = PROMPT_TEMPLATE_EN

                prompt = prompt_template.format(condition=condition, question=question)

                response = requests.post(api_url, headers=headers, json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }},
                            ],
                        },
                    ],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                })

                if response.status_code == 200:
                    result = response.json()
                    response_content = result["choices"][0]["message"]["content"].strip()
                    qa_pair["model_output"] = response_content
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
                else:
                    print(f"Error {response.status_code}: {response.text}")


def main():
    parser = argparse.ArgumentParser(description="GPT API inference for math/physics/chemistry tasks")
    parser.add_argument("--input_json",   required=True, help="Path to dataset JSON file")
    parser.add_argument("--images_dir",   required=True, help="Directory containing images")
    parser.add_argument("--output_jsonl", required=True, help="Output JSONL path (append mode)")
    parser.add_argument("--language",     choices=["zh", "en"], default="zh",
                        help="Prompt language: zh (Chinese) or en (English)")
    parser.add_argument("--model",        default="gpt-4o", help="Model name")
    parser.add_argument("--max_tokens",   type=int, default=2048)
    parser.add_argument("--temperature",  type=float, default=0.7)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/")
    api_url = f"{api_base}/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    with open(args.input_json, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)

    run_inference(
        input_data=input_data,
        images_dir=args.images_dir,
        output_file=args.output_jsonl,
        api_url=api_url,
        headers=headers,
        language=args.language,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    print(f"Done. Results saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
