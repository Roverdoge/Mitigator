from __future__ import annotations
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[1]

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0

def f1(precision: float, recall: float) -> float:
    return divide(2.0 * precision * recall, precision + recall)

def evaluate(operations: list[dict[str, Any]], pairs: list[dict[str, Any]], assignments: list[dict[str, Any]]) -> dict[str, Any]:
    operation_by_uid = {str(row['operation_uid']): row for row in operations}
    cluster_by_uid = {str(row['operation_uid']): int(row['cluster_id']) for row in assignments}
    if set(cluster_by_uid) != set(operation_by_uid):
        raise ValueError('assignment and operation UID sets differ')
    clusters: dict[int, list[dict[str, Any]]] = {}
    for uid, cluster_id in cluster_by_uid.items():
        if cluster_id >= 0:
            clusters.setdefault(cluster_id, []).append(operation_by_uid[uid])
    clustered = sum((len(rows) for rows in clusters.values()))
    weighted_core = 0.0
    for rows in clusters.values():
        operators = Counter((str(row['operator']) for row in rows))
        namespaces = Counter((str(row['namespace']) for row in rows))
        operator_purity = max(operators.values()) / len(rows)
        namespace_purity = max(namespaces.values()) / len(rows)
        weighted_core += len(rows) * (0.55 * operator_purity + 0.45 * namespace_purity)
    tp = fp = tn = fn = 0
    by_category: dict[str, Counter[str]] = {}
    for pair in pairs:
        left = cluster_by_uid[str(pair['action_a_id'])]
        right = cluster_by_uid[str(pair['action_b_id'])]
        predicted = 'SAME' if left >= 0 and left == right else 'DIFFERENT'
        gold = str(pair['relation'])
        tp += int(gold == 'SAME' and predicted == 'SAME')
        fp += int(gold == 'DIFFERENT' and predicted == 'SAME')
        tn += int(gold == 'DIFFERENT' and predicted == 'DIFFERENT')
        fn += int(gold == 'SAME' and predicted == 'DIFFERENT')
        category = str(pair.get('sampling_stratum', '?'))
        by_category.setdefault(category, Counter())['total'] += 1
        by_category[category]['correct'] += int(gold == predicted)
    total = tp + fp + tn + fn
    same_precision = divide(tp, tp + fp)
    same_recall = divide(tp, tp + fn)
    different_precision = divide(tn, tn + fn)
    different_recall = divide(tn, tn + fp)
    same_f1 = f1(same_precision, same_recall)
    different_f1 = f1(different_precision, different_recall)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {'clusters': len(clusters), 'coverage': divide(clustered, len(operations)), 'action_core': divide(weighted_core, clustered), 'accuracy': divide(tp + tn, total), 'balanced_accuracy': (same_recall + different_recall) / 2.0, 'same_precision': same_precision, 'same_recall': same_recall, 'same_f1': same_f1, 'different_precision': different_precision, 'different_recall': different_recall, 'different_f1': different_f1, 'macro_f1': (same_f1 + different_f1) / 2.0, 'mcc': divide(tp * tn - fp * fn, denominator), 'category_accuracy': {key: divide(value['correct'], value['total']) for key, value in sorted(by_category.items())}}

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--operations', type=Path, default=ROOT / 'data/offline_operations.jsonl')
    parser.add_argument('--pairs', type=Path, default=ROOT / 'data/offline_pairwise_benchmark.jsonl')
    parser.add_argument('--assignments', type=Path, default=ROOT / 'output/offline/assignments.jsonl')
    parser.add_argument('--method', default='Ours')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    operations = read_jsonl(args.operations)
    pairs = read_jsonl(args.pairs)
    result = {args.method: evaluate(operations, pairs, read_jsonl(args.assignments))}
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + '\n', encoding='utf-8')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
