# python extract_answer.py --input /data/workspace/symbol/language_symbol/deepseek-vl2-tiny-2048/predictions.jsonl --output /data/workspace/symbol/language_symbol/deepseek-vl2-tiny-2048/predictions-new.jsonl

import json
import re

def extract_prediction(text):
    # 提取 \\boxed{...} 内的内容，否则返回原文本
    match = re.search(r'\\boxed\{(.*?)\}', text)
    if match:
        return match.group(1)
    else:
        return text

def process_jsonl(input_path, output_path):
    count_total = 0
    count_boxed = 0
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            data = json.loads(line)
            count_total += 1
            model_output = data.get('model_output', '')
            match = re.search(r'\\boxed\{(.*?)\}', model_output)
            if match:
                prediction = match.group(1)
                count_boxed += 1
            else:
                prediction = model_output
            data['prediction'] = prediction
            fout.write(json.dumps(data, ensure_ascii=False) + '\n')
    print(f"处理总样本数: {count_total}, 成功从boxed提取: {count_boxed} 条，未提取直接复制: {count_total - count_boxed} 条")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='提取model_output中boxed内容为prediction，若无则直接赋予原内容')
    parser.add_argument('--input', required=True, help='输入jsonl文件路径')
    parser.add_argument('--output', required=True, help='输出jsonl文件路径')
    args = parser.parse_args()
    process_jsonl(args.input, args.output)