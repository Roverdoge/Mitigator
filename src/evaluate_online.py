from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[1]

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0

def evaluate(manifest: list[dict[str, Any]], predictions: list[dict[str, Any]], registry: dict[str, Any], missing_as_wrong: bool) -> dict[str, Any]:
    allowed = {str(action['action_id']) for action in registry['actions']} | {str(registry.get('reject_label') or 'UNMAPPED')}
    prediction_by_uid = {str(row['operation_uid']): str(row['action_id']) if str(row.get('action_id')) in allowed else '__INVALID__' for row in predictions if row.get('operation_uid') and row.get('valid', True)}
    manifest_uids = {str(row['operation_uid']) for row in manifest}
    valid_uids = manifest_uids & set(prediction_by_uid)
    evaluation_manifest = manifest if missing_as_wrong else [row for row in manifest if str(row['operation_uid']) in valid_uids]
    gold = [str(row['gold_action_id']) for row in evaluation_manifest]
    predicted = [prediction_by_uid.get(str(row['operation_uid']), '__MISSING__') for row in evaluation_manifest]
    labels = sorted(set(gold))
    per_label: dict[str, dict[str, float | int]] = {}
    for label in labels:
        support = sum((value == label for value in gold))
        predicted_count = sum((value == label for value in predicted))
        true_positive = sum((left == label and right == label for left, right in zip(gold, predicted)))
        precision = divide(true_positive, predicted_count)
        recall = divide(true_positive, support)
        score = divide(2.0 * precision * recall, precision + recall)
        per_label[label] = {'support': support, 'predicted': predicted_count, 'true_positive': true_positive, 'precision': precision, 'recall': recall, 'f1': score}
    correct = sum((left == right for left, right in zip(gold, predicted)))
    mapped = [index for index, value in enumerate(gold) if value != 'UNMAPPED']
    unmapped = [index for index, value in enumerate(gold) if value == 'UNMAPPED']
    return {'operations': len(manifest), 'valid_predictions': len(valid_uids), 'coverage': divide(len(valid_uids), len(manifest)), 'action_accuracy': divide(sum((gold[index] == predicted[index] for index in mapped)), len(mapped)), 'unmapped_accuracy': divide(sum((gold[index] == predicted[index] for index in unmapped)), len(unmapped)), 'accuracy': divide(correct, len(evaluation_manifest)), 'macro_precision': divide(sum((float(row['precision']) for row in per_label.values())), len(per_label)), 'macro_recall': divide(sum((float(row['recall']) for row in per_label.values())), len(per_label)), 'macro_f1': divide(sum((float(row['f1']) for row in per_label.values())), len(per_label))}

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/online_evaluation_holdout.jsonl')
    parser.add_argument('--registry', type=Path, default=ROOT / 'data/action_registry_holdout.json')
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--method', default='Method')
    parser.add_argument('--ignore-missing', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    manifest = read_jsonl(args.manifest)
    registry = json.loads(args.registry.read_text(encoding='utf-8'))
    result = {args.method: evaluate(manifest, read_jsonl(args.predictions), registry, not args.ignore_missing)}
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + '\n', encoding='utf-8')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
