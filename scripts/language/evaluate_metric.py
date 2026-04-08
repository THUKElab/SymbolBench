import string
import re

import json
from collections import defaultdict

def read_jsonl(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return [json.loads(line.strip()) for line in f]

def write_jsonl(filename, data_list):
    with open(filename, 'w', encoding='utf-8') as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def levenshtein(s1, s2):
    if len(s1) < len(s2): return levenshtein(s2, s1)
    if len(s2) == 0: return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i+1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def f1_score(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 1 if tp==0 else 0
    recall = tp / (tp + fn) if (tp + fn) else 1 if tp==0 else 0
    return 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0, precision, recall

def task1_metrics(ans, pred):
    ans_chars = list(ans)
    pred_chars = list(pred)
    def find_X_indices(lst): return [i for i, c in enumerate(lst) if c == 'X']
    ans_x_idx = set(find_X_indices(ans_chars))
    pred_x_idx = set(find_X_indices(pred_chars))
    tp = len(ans_x_idx & pred_x_idx)
    fp = len(pred_x_idx - ans_x_idx)
    fn = len(ans_x_idx - pred_x_idx)
    f1, precision, recall = f1_score(tp, fp, fn)
    return {
        'x_f1': round(f1, 4),
        'x_precision': round(precision, 4),
        'x_recall': round(recall, 4),
        'X_count_answer': len(ans_x_idx),
        'X_count_pred': len(pred_x_idx)
    }

def task2_metrics(ans, pred):
    try:
        ans_obj = json.loads(ans) if isinstance(ans, str) else ans
        pred_str = pred.strip()
        if pred_str.startswith("```json"): pred_str = pred_str[7:]
        if pred_str.startswith("```"): pred_str = pred_str[3:]
        if pred_str.endswith("```"): pred_str = pred_str[:-3]
        pred_obj = json.loads(pred_str)
    except Exception:
        pred_obj = {"n": -1, "diffs": []}
    def src_idx_set(obj):
        return set((d['idx'], d['src']) for d in obj.get('diffs', []))
    ans_set = src_idx_set(ans_obj)
    pred_set = src_idx_set(pred_obj)
    tp = len(ans_set & pred_set)
    fp = len(pred_set - ans_set)
    fn = len(ans_set - pred_set)
    f1, precision, recall = f1_score(tp, fp, fn)
    return {
        'src_idx_f1': round(f1, 4),
        'src_idx_precision': round(precision, 4),
        'src_idx_recall': round(recall, 4),
        'src_idx_count_answer': len(ans_set),
        'src_idx_count_pred': len(pred_set)
    }

def normalize_text(s):
    # 去掉所有标点和所有空白符，包括中文标点
    s = s.strip()
    # 英文标点（string.punctuation），以及所有空白符号（\s）
    s = re.sub(r'[\s{}]+'.format(re.escape(string.punctuation)), '', s)
    # 中文标点（可以根据需要删减）
    s = re.sub(r'[。？！，、；：“”‘’（）《》〈〉……——【】]', '', s)
    return s

def task3_metrics(ans, pred):
    ans_n = normalize_text(ans)
    pred_n = normalize_text(pred)
    em = int(ans_n == pred_n)
    ed = levenshtein(ans_n, pred_n)
    return {
        'exact_match': em,
        'edit_distance': ed
    }

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Rule-based metric evaluation for language tasks")
    parser.add_argument("--input",   required=True, help="Path to predictions.jsonl")
    parser.add_argument("--score",   required=True, help="Output path for per-sample judgements (score.jsonl)")
    parser.add_argument("--metrics", required=True, help="Output path for aggregated metrics (metrics.json)")
    args = parser.parse_args()

    input_file = args.input
    output_judgement_file = args.score
    output_metric_file = args.metrics

    data = read_jsonl(input_file)
    metrics_collector = defaultdict(lambda: defaultdict(list))
    judgements = []
    skipped_count = 0

    for entry in data:
        # 跳过 prediction 字段缺失或为空的样本
        pred = entry.get('prediction', None)
        if (pred is None) or (str(pred).strip()==''):
            skipped_count += 1
            continue

        ans = entry.get('answer', '').strip()
        level = str(entry.get('level', 'UNK'))
        task_type = str(entry.get('task_type', 'UNK'))

        judgement = {}
        if task_type == '1':
            metric = task1_metrics(ans, pred)
            for k, v in metric.items():
                metrics_collector['Task1'][k].append(v)
                metrics_collector[f'Task1-Level{level}'][k].append(v)
            judgement = {'x_f1': metric['x_f1']}
        elif task_type == '2':
            metric = task2_metrics(ans, pred)
            for k, v in metric.items():
                metrics_collector['Task2'][k].append(v)
                metrics_collector[f'Task2-Level{level}'][k].append(v)
            judgement = {'src_idx_f1': metric['src_idx_f1']}
        elif task_type == '3':
            metric = task3_metrics(ans, pred)
            for k, v in metric.items():
                metrics_collector['Task3'][k].append(v)
                metrics_collector[f'Task3-Level{level}'][k].append(v)
            judgement = {'exact_match': metric['exact_match']}
        else:
            judgement = {'error': 'unknown task_type'}
        entry['judgement'] = judgement
        judgements.append(entry)

    write_jsonl(output_judgement_file, judgements)

    # 汇总
    metric_summary = {}
    for group, group_metrics in metrics_collector.items():
        metric_summary[group] = {}
        for k, values in group_metrics.items():
            if k in ['exact_match']:
                metric_summary[group][k] = round(sum(values)/len(values), 4) if values else 0
            elif k in ['edit_distance']:
                metric_summary[group][k] = round(sum(values)/len(values), 4) if values else 0
            else:
                metric_summary[group][k] = round(sum(values)/len(values), 4) if values else 0

    metric_summary['skipped_samples'] = skipped_count

    with open(output_metric_file, 'w', encoding='utf-8') as f:
        json.dump(metric_summary, f, ensure_ascii=False, indent=2)

    print(f'评估完成！已跳过 {skipped_count} 条 prediction 为空的数据。结果见 {output_judgement_file} 和 {output_metric_file}')

if __name__ == '__main__':
    main()