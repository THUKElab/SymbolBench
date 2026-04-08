"""
GPT_idiom.py – Few-shot inference for the Emoji → Idiom/Word task.

Usage:
    export OPENAI_API_KEY="sk-xxxx"
    python GPT_idiom.py \
        --image       data/emoji/Chinese_idiom_4/chengyu_4/sample.jpg \
        --example     data/emoji/Chinese_idiom_4/chengyu_4/example.jpg \
        --example_ans "马到成功" \
        --api_base    https://api.openai.com/v1

The script encodes both the target image and one example image as base64,
then sends a few-shot multimodal request to gpt-4o.
"""

import argparse
import base64
import os
import sys
import requests


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def infer(
    api_key: str,
    api_base: str,
    image_path: str,
    example_image_path: str,
    example_answer: str,
    model: str = "gpt-4o",
    max_tokens: int = 300,
) -> dict:
    base64_image = encode_image(image_path)
    base64_example = encode_image(example_image_path)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "What is the Chinese idiom represented by the emojis in this image? "
                            "Output format: 'The idiom is...'."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Here are some examples about the emoji images and the "
                            "corresponding idioms. Emojis come first, followed by the idiom."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_example}"},
                    },
                    {
                        "type": "text",
                        "text": f"The idiom is {example_answer}.",
                    },
                ],
            }
        ],
        "max_tokens": max_tokens,
    }

    response = requests.post(f"{api_base.rstrip('/')}/chat/completions", headers=headers, json=payload)
    return response.json()


def main():
    parser = argparse.ArgumentParser(description="GPT-4o few-shot emoji→idiom inference")
    parser.add_argument("--image", required=True, help="Path to the target emoji image")
    parser.add_argument("--example", required=True, help="Path to the few-shot example image")
    parser.add_argument("--example_ans", required=True, help="Ground-truth idiom for the example image")
    parser.add_argument("--model", default="gpt-4o", help="Model name (default: gpt-4o)")
    parser.add_argument(
        "--api_base",
        default=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
        help="OpenAI API base URL (or proxy). Reads OPENAI_API_BASE env var if not set.",
    )
    parser.add_argument("--max_tokens", type=int, default=300)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    result = infer(
        api_key=api_key,
        api_base=args.api_base,
        image_path=args.image,
        example_image_path=args.example,
        example_answer=args.example_ans,
        model=args.model,
        max_tokens=args.max_tokens,
    )
    print(result)


if __name__ == "__main__":
    main()
