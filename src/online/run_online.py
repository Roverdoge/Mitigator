from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from llm_client import CompatibleChatClient
DEFAULT_SOURCE = REPO_ROOT / 'data/online_evaluation_holdout.jsonl'
DEFAULT_GOLD = DEFAULT_SOURCE
DEFAULT_REGISTRY = REPO_ROOT / 'data/action_registry_holdout.json'
DEFAULT_OUTPUT = REPO_ROOT / 'output/online/full_method'
TRANSITION_SYSTEM = 'You extract one evidence-grounded host state transition from an already marked vulnerability-mitigation operation.\nDo not classify it into a predefined action. Represent the concrete mechanism and intended host-state change expressed by the marked operation.\nReturn exactly one JSON object with keys: operation_uid, operator, target_namespace, target_type, target_name, mechanism, precondition, postcondition, evidence_span.\nUse concise strings. Copy evidence_span verbatim from OPERATION EVIDENCE. Use an empty string for an unstated field. Output no Markdown.'

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f'invalid JSONL at {path}:{line_number}: {error}') from error
    return rows

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')

def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def build_manifest(source_path: Path, gold_path: Path, registry: dict[str, Any]) -> list[dict[str, Any]]:
    source_by_uid = {str(row['operation_uid']): row for row in read_jsonl(source_path)}
    gold_rows = read_jsonl(gold_path)
    reject_label = str(registry.get('reject_label') or 'UNMAPPED')
    allowed = {str(action['action_id']) for action in registry['actions']} | {reject_label}
    manifest: list[dict[str, Any]] = []
    seen: set[str] = set()
    for gold in gold_rows:
        uid = str(gold['operation_uid'])
        if uid in seen:
            raise ValueError(f'duplicate gold operation_uid: {uid}')
        seen.add(uid)
        action_id = str(gold.get('action_id') or gold['gold_action_id'])
        if action_id not in allowed:
            raise ValueError(f'gold label outside Registry for {uid}: {action_id}')
        source = source_by_uid.get(uid)
        if source is None:
            raise ValueError(f'gold operation missing from source manifest: {uid}')
        manifest.append({'operation_uid': uid, 'source_text': str(source['source_text']), 'operation_evidence': str(source['operation_evidence']), 'gold_action_id': action_id})
    return sorted(manifest, key=lambda row: row['operation_uid'])

def build_prediction_manifest(source_path: Path) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in read_jsonl(source_path):
        uid = str(source['operation_uid'])
        if uid in seen:
            raise ValueError(f'duplicate source operation_uid: {uid}')
        seen.add(uid)
        manifest.append({'operation_uid': uid, 'source_text': str(source['source_text']), 'operation_evidence': str(source['operation_evidence'])})
    return sorted(manifest, key=lambda row: row['operation_uid'])

def transition_user(item: dict[str, Any]) -> str:
    return f"Extract the state transition for the marked operation.\n\noperation_uid: {item['operation_uid']}\nSOURCE TEXT:\n{item['source_text']}\n\nOPERATION EVIDENCE:\n{item['operation_evidence']}"

def registry_system(registry: dict[str, Any]) -> tuple[str, dict[str, str]]:
    name_by_id = {str(action['action_id']): str(action['canonical_name']) for action in registry['actions']}
    reject_label = str(registry.get('reject_label') or 'UNMAPPED')
    name_by_id[reject_label] = reject_label
    lines = ['You classify one evidence-grounded HOST mitigation state transition into exactly one frozen Action Registry entry or UNMAPPED.', 'This is zero-shot classification: no demonstrations or labeled examples are provided.', 'Use the transition mechanism and intended state change, not merely the security goal or side effect.', 'Match operator first, then target namespace/type, mechanism, and intended postcondition.', 'Return UNMAPPED only when no registered definition is defensible.', '', 'FROZEN ACTION REGISTRY:']
    for action in registry['actions']:
        signature = action['transition_signature']
        nearest = action.get('nearest_confusable_actions') or []
        nearest_text = ', '.join((f"{row['action_id']} {name_by_id[str(row['action_id'])]}" for row in nearest[:2])) or 'none'
        lines.extend([f"- {action['action_id']} | {action['canonical_name']}", f"  Definition: {action['definition']}", f"  Signature: operator={signature['operator_family']}; namespace={signature['target_namespace']}; target_type={signature['dominant_target_type']}; postcondition={signature['dominant_postcondition']}.", f"  Boundary: {action['decision_boundary']}", f'  Confusable: {nearest_text}.'])
    lines.extend(['- UNMAPPED | no defensible registered action', '', 'Return exactly one JSON object and no Markdown:', '{"operation_uid":"exact UID","action_id":"ACT-xxx|UNMAPPED","canonical_name":"exact Registry name|UNMAPPED","confidence":0.0,"rationale":"one concise sentence"}'])
    return ('\n'.join(lines), name_by_id)

def classification_user(item: dict[str, Any], transition: dict[str, Any]) -> str:
    return f"operation_uid: {item['operation_uid']}\nOPERATION EVIDENCE:\n{item['operation_evidence']}\n\nSTATE TRANSITION:\n" + json.dumps(transition, ensure_ascii=False, indent=2)

def direct_registry_system(registry: dict[str, Any]) -> tuple[str, dict[str, str]]:
    system, name_by_id = registry_system(registry)
    lines = system.splitlines()
    lines[0] = 'You directly classify one marked HOST mitigation operation from its verbatim operation evidence into exactly one frozen Action Registry entry or UNMAPPED.'
    lines.insert(1, 'No structured state-transition representation is available; infer the transition only from the supplied operation evidence.')
    return ('\n'.join(lines), name_by_id)

def no_transition_structuring_system(registry: dict[str, Any]) -> tuple[str, dict[str, str]]:
    name_by_id = {str(action['action_id']): str(action['canonical_name']) for action in registry['actions']}
    reject_label = str(registry.get('reject_label') or 'UNMAPPED')
    name_by_id[reject_label] = reject_label
    label_lines = []
    for action in registry['actions']:
        canonical_name = str(action['canonical_name'])
        gloss = canonical_name.replace('_', ' ').lower()
        label_lines.append(f"- {action['action_id']} | {canonical_name}: {gloss}.")
    label_lines.append(f'- {reject_label} | no suitable listed label')
    system = '\n'.join(['You directly classify one marked HOST mitigation operation from its verbatim operation evidence into exactly one label from the list below.', 'This is zero-shot classification: no examples are provided.', 'Use only the ordinary-language meaning of the evidence and label names.', f'Return {reject_label} when none of the listed labels is suitable.', '', 'LABEL LIST:', *label_lines, '', 'Return exactly one JSON object and no Markdown:', '{"operation_uid":"exact UID","action_id":"ACT-xxx|UNMAPPED","canonical_name":"exact listed name|UNMAPPED","confidence":0.0,"rationale":"one concise sentence"}'])
    return (system, name_by_id)

def text_only_flat_labels_system(registry: dict[str, Any]) -> tuple[str, dict[str, str]]:
    name_by_id = {str(action['action_id']): str(action['canonical_name']) for action in registry['actions']}
    reject_label = str(registry.get('reject_label') or 'UNMAPPED')
    name_by_id[reject_label] = reject_label
    label_lines = [f'- {action_id} | {canonical_name}' for action_id, canonical_name in name_by_id.items()]
    system = '\n'.join(['Classify one marked vulnerability-mitigation operation into exactly one label from the output vocabulary below.', 'This is a zero-shot text-only ablation. Use only the ordinary-language meaning of the supplied operation evidence and label names.', 'No examples, structured state transition, action definitions, decision boundaries, signatures, hierarchy, or confusable-action guidance are available.', f'Return {reject_label} when no listed label is suitable.', '', 'OUTPUT LABEL VOCABULARY:', *label_lines, '', 'Return exactly one JSON object and no Markdown:', '{"operation_uid":"exact UID","action_id":"ACT-xxx|UNMAPPED","canonical_name":"exact listed name|UNMAPPED","confidence":0.0,"rationale":"one concise sentence"}'])
    return (system, name_by_id)

def flat_label_system(registry: dict[str, Any]) -> tuple[str, dict[str, str]]:
    name_by_id = {str(action['action_id']): str(action['canonical_name']) for action in registry['actions']}
    reject_label = str(registry.get('reject_label') or 'UNMAPPED')
    name_by_id[reject_label] = reject_label
    label_lines = '\n'.join((f'- {action_id} | {name}' for action_id, name in name_by_id.items()))
    system = f'You classify one structured HOST mitigation transition into exactly one label from the flat closed label list below.\nNo Registry definitions, transition signatures, decision boundaries, confusable-action guidance, hierarchy, or labeled examples are available.\nInfer label meaning only from its ID/name and the supplied operation evidence and state transition.\n\nFLAT LABEL LIST:\n{label_lines}\n\nReturn exactly one JSON object and no Markdown:\n{{"operation_uid":"exact UID","action_id":"ACT-xxx|UNMAPPED","canonical_name":"exact listed name|UNMAPPED","confidence":0.0,"rationale":"one concise sentence"}}'
    return (system, name_by_id)

def ablation_user(item: dict[str, Any], mode: str, transition: dict[str, Any] | None) -> str:
    common = f"operation_uid: {item['operation_uid']}\nOPERATION EVIDENCE:\n{item['operation_evidence']}"
    if mode in {'direct_canonicalization', 'no_transition_structuring', 'text_only_flat_labels'}:
        return common
    if transition is None:
        raise ValueError(f'mode {mode} requires a state transition')
    return common + '\n\nSTATE TRANSITION:\n' + json.dumps(transition, ensure_ascii=False, indent=2)

def validate_transition(candidate: dict[str, Any], item: dict[str, Any]) -> list[str]:
    required = ('operation_uid', 'operator', 'target_namespace', 'target_type', 'target_name', 'mechanism', 'precondition', 'postcondition', 'evidence_span')
    issues: list[str] = []
    if candidate.get('operation_uid') != item['operation_uid']:
        issues.append('operation_uid mismatch')
    for key in required:
        if not isinstance(candidate.get(key), str):
            issues.append(f'{key} must be a string')
    return issues

def validate_prediction(candidate: dict[str, Any], item: dict[str, Any], name_by_id: dict[str, str]) -> list[str]:
    issues: list[str] = []
    action_id = candidate.get('action_id')
    allowed = set(name_by_id) | {'UNMAPPED'}
    if action_id not in allowed:
        issues.append('action_id is not an allowed Registry label')
    expected_name = name_by_id.get(str(action_id), 'UNMAPPED')
    if candidate.get('canonical_name') != expected_name:
        issues.append('canonical_name does not match action_id')
    confidence = candidate.get('confidence')
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        issues.append('confidence must be in [0,1]')
    if not isinstance(candidate.get('rationale'), str) or not candidate.get('rationale'):
        issues.append('rationale must be a non-empty string')
    return issues

def call_with_repair(client: CompatibleChatClient, system: str, user: str, item: dict[str, Any], validator: Callable[[dict[str, Any], dict[str, Any]], list[str]]) -> tuple[dict[str, Any], bool, float]:
    started = time.perf_counter()
    candidate = client.complete_json(system, user)
    issues = validator(candidate, item)
    repaired = False
    if issues:
        repaired = True
        repair_user = user + '\n\nRepair the previous JSON. Resolve these validation errors: ' + json.dumps(issues, ensure_ascii=False) + '\nPrevious output: ' + json.dumps(candidate, ensure_ascii=False)
        candidate = client.complete_json(system, repair_user)
        issues = validator(candidate, item)
    if issues:
        raise ValueError('; '.join(issues))
    return (candidate, repaired, time.perf_counter() - started)

def completed_uids(path: Path) -> set[str]:
    return {str(row['operation_uid']) for row in read_jsonl(path) if row.get('valid') and row.get('operation_uid')}

def parallel_run(*, stage: str, pending: list[dict[str, Any]], workers: int, call: Callable[[dict[str, Any]], dict[str, Any]], output_path: Path, error_path: Path) -> dict[str, int]:
    stats = {'pending': len(pending), 'processed': 0, 'failed': 0}

    def safe(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, Exception | None]:
        try:
            return (item, call(item), None)
        except Exception as error:
            return (item, None, error)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=stage) as executor:
        futures = [executor.submit(safe, item) for item in pending]
        for index, future in enumerate(as_completed(futures), 1):
            item, row, error = future.result()
            if error is None:
                append_jsonl(output_path, row or {})
                stats['processed'] += 1
            else:
                append_jsonl(error_path, {'stage': stage, 'operation_uid': item['operation_uid'], 'error': f'{type(error).__name__}: {error}', 'timestamp': time.time()})
                stats['failed'] += 1
                logging.error('%s failed %s: %s', stage, item['operation_uid'], error)
            if index % 50 == 0 or index == len(futures):
                logging.info('%s progress %s/%s', stage, index, len(futures))
    return stats

def run_transitions(manifest: list[dict[str, Any]], output_dir: Path, client: CompatibleChatClient, workers: int) -> dict[str, int]:
    output = output_dir / 'state_transitions.jsonl'
    errors = output_dir / 'state_transition_errors.jsonl'
    done = completed_uids(output)
    pending = [row for row in manifest if row['operation_uid'] not in done]

    def call(item: dict[str, Any]) -> dict[str, Any]:
        candidate, repaired, latency = call_with_repair(client, TRANSITION_SYSTEM, transition_user(item), item, validate_transition)
        candidate['evidence_span'] = item['operation_evidence']
        return {**candidate, 'valid': True, 'repaired': repaired, 'latency_seconds': latency, 'model': client.model, 'prompt_version': 'action-50-transition-stage-v1'}
    return parallel_run(stage='transition', pending=pending, workers=workers, call=call, output_path=output, error_path=errors)

def run_classification(manifest: list[dict[str, Any]], output_dir: Path, client: CompatibleChatClient, workers: int, system: str, name_by_id: dict[str, str]) -> dict[str, int]:
    output = output_dir / 'predictions_full.jsonl'
    errors = output_dir / 'classification_errors.jsonl'
    done = completed_uids(output)
    transitions = {str(row['operation_uid']): row for row in read_jsonl(output_dir / 'state_transitions.jsonl') if row.get('valid')}
    pending = [row for row in manifest if row['operation_uid'] not in done and row['operation_uid'] in transitions]

    def call(item: dict[str, Any]) -> dict[str, Any]:
        uid = item['operation_uid']
        validator = lambda candidate, current: validate_prediction(candidate, current, name_by_id)
        candidate, repaired, latency = call_with_repair(client, system, classification_user(item, transitions[uid]), item, validator)
        return {**candidate, 'valid': True, 'repaired': repaired, 'latency_seconds': latency, 'model': client.model, 'prompt_version': 'action-50-registry-classification-stage-v1'}
    return parallel_run(stage='classification', pending=pending, workers=workers, call=call, output_path=output, error_path=errors)

def run_ablation_mode(mode: str, manifest: list[dict[str, Any]], output_dir: Path, client: CompatibleChatClient, workers: int, system: str, name_by_id: dict[str, str]) -> dict[str, int]:
    output = output_dir / f'predictions_{mode}.jsonl'
    errors = output_dir / f'errors_{mode}.jsonl'
    done = completed_uids(output)
    transitions = {str(row['operation_uid']): row for row in read_jsonl(output_dir / 'state_transitions.jsonl') if row.get('valid')}
    pending = [row for row in manifest if row['operation_uid'] not in done]
    if mode not in {'direct_canonicalization', 'no_transition_structuring', 'text_only_flat_labels'}:
        pending = [row for row in pending if row['operation_uid'] in transitions]

    def call(item: dict[str, Any]) -> dict[str, Any]:
        transition = transitions.get(item['operation_uid'])
        validator = lambda candidate, current: validate_prediction(candidate, current, name_by_id)
        candidate, repaired, latency = call_with_repair(client, system, ablation_user(item, mode, transition), item, validator)
        return {**candidate, 'operation_uid': item['operation_uid'], 'mode': mode, 'valid': True, 'repaired': repaired, 'latency_seconds': latency, 'model': client.model, 'prompt_version': 'action-50-controlled-ablation-v1'}
    return parallel_run(stage=mode, pending=pending, workers=workers, call=call, output_path=output, error_path=errors)

def evaluate(manifest: list[dict[str, Any]], predictions: list[dict[str, Any]], name_by_id: dict[str, str]) -> dict[str, Any]:
    gold_by_uid = {str(row['operation_uid']): row for row in manifest}
    pred_by_uid = {str(row['operation_uid']): row for row in predictions if row.get('valid') and row.get('operation_uid') in gold_by_uid}
    paired = [(gold_by_uid[uid], pred_by_uid[uid]) for uid in gold_by_uid if uid in pred_by_uid]
    gold = [row[0]['gold_action_id'] for row in paired]
    pred = [row[1]['action_id'] for row in paired]
    gold_count = Counter(gold)
    pred_count = Counter(pred)
    tp_count = Counter((g for g, p in zip(gold, pred) if g == p))
    labels = sorted(name_by_id)
    per_label: dict[str, dict[str, Any]] = {}
    for label in labels:
        support = gold_count[label]
        predicted = pred_count[label]
        tp = tp_count[label]
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {'canonical_name': name_by_id[label], 'support': support, 'predicted': predicted, 'tp': tp, 'precision': precision, 'recall': recall, 'f1': f1}
    observed = [label for label in labels if gold_count[label]]
    total = len(paired)
    correct = sum((g == p for g, p in zip(gold, pred)))
    macro = lambda key: sum((per_label[label][key] for label in observed)) / len(observed) if observed else 0.0
    weighted = lambda key: sum((per_label[label][key] * gold_count[label] for label in observed)) / total if total else 0.0
    wrong = Counter(((g, p) for g, p in zip(gold, pred) if g != p))
    result = {'manifest_size': len(manifest), 'valid_predictions': total, 'prediction_coverage': total / len(manifest) if manifest else 0.0, 'accuracy': correct / total if total else 0.0, 'macro_precision': macro('precision'), 'macro_recall': macro('recall'), 'macro_f1': macro('f1'), 'weighted_precision': weighted('precision'), 'weighted_recall': weighted('recall'), 'weighted_f1': weighted('f1'), 'observed_gold_labels': len(observed), 'unmapped_predictions': pred_count['UNMAPPED'], 'top_confusions': [{'gold': g, 'predicted': p, 'count': count} for (g, p), count in wrong.most_common(20)], 'per_label': per_label}
    return result

def write_report(output_dir: Path, metrics: dict[str, Any]) -> None:
    lines = ['# 50-action 两阶段分类实验', '', '流程：逐字 operation evidence → 开放状态转移抽取 → 冻结 Action Registry 引导分类。', '本结果在当前完整 reference candidate set 上计算，用于内部方法评估，不宣称为 held-out 泛化结果。', '', '| 指标 | 结果 |', '|---|---:|', f"| Gold 样本 | {metrics['manifest_size']} |", f"| 有效预测 | {metrics['valid_predictions']} |", f"| Prediction coverage | {metrics['prediction_coverage']:.4f} |", f"| Accuracy | {metrics['accuracy']:.4f} |", f"| Macro Precision | {metrics['macro_precision']:.4f} |", f"| Macro Recall | {metrics['macro_recall']:.4f} |", f"| Macro F1 | {metrics['macro_f1']:.4f} |", f"| Weighted Precision | {metrics['weighted_precision']:.4f} |", f"| Weighted Recall | {metrics['weighted_recall']:.4f} |", f"| Weighted F1 | {metrics['weighted_f1']:.4f} |", f"| Gold 中出现的动作类别 | {metrics['observed_gold_labels']} |", f"| UNMAPPED 预测 | {metrics['unmapped_predictions']} |", '', '## 主要混淆', '', '| Gold | Predicted | Count |', '|---|---|---:|']
    lines.extend((f"| {row['gold']} | {row['predicted']} | {row['count']} |" for row in metrics['top_confusions']))
    (output_dir / 'TWO_STAGE_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

def write_ablation_report(output_dir: Path, results: dict[str, dict[str, Any]]) -> None:
    lines = ['# 50-action 两种模块消融', '', '三种模式使用同一 Gold set 和相同 operation evidence。Full 与 w/o Registry Guidance 复用同一份状态转移输出。', '', '| Mode | Coverage | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | UNMAPPED |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    labels = {'full': 'Full', 'direct_canonicalization': 'w/o Transition Structuring', 'no_registry_guidance': 'w/o Registry Guidance'}
    for mode in ('full', 'direct_canonicalization', 'no_registry_guidance'):
        metric = results[mode]
        lines.append(f"| {labels[mode]} | {metric['prediction_coverage']:.4f} | {metric['accuracy']:.4f} | {metric['macro_precision']:.4f} | {metric['macro_recall']:.4f} | {metric['macro_f1']:.4f} | {metric['weighted_f1']:.4f} | {metric['unmapped_predictions']} |")
    full = results['full']
    lines.extend(['', '## 相对 Full 的变化', ''])
    for mode in ('direct_canonicalization', 'no_registry_guidance'):
        metric = results[mode]
        lines.append(f"- {labels[mode]}: Accuracy {metric['accuracy'] - full['accuracy']:+.4f}; Macro-F1 {metric['macro_f1'] - full['macro_f1']:+.4f}.")
    lines.extend(['', '该结果使用完整 reference candidate set，属于内部组件有效性评估，不作为 held-out 泛化指标。'])
    (output_dir / 'ABLATION_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run the 50-action two-stage classifier.')
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--gold', type=Path, default=DEFAULT_GOLD)
    parser.add_argument('--registry', type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model', default=os.getenv('ONLINE_MODEL', 'deepseek-v4-flash'))
    parser.add_argument('--base-url', default=os.getenv('ONLINE_API_BASE', 'https://api.deepseek.com'))
    parser.add_argument('--thinking', choices=('enabled', 'disabled'), default='enabled')
    parser.add_argument('--workers', type=int, default=128)
    parser.add_argument('--timeout', type=float, default=180.0)
    parser.add_argument('--max-retries', type=int, default=3)
    parser.add_argument('--replicate-id', default='unspecified', help='Audit-only identifier for an independent stochastic replicate. It is not sent to the model and does not claim server-side seed control.')
    parser.add_argument('--rebuild-manifest', action='store_true')
    parser.add_argument('--prediction-only', action='store_true', help='Run transition extraction and registry classification over every source row without requiring or evaluating gold labels.')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--ablations-only', action='store_true', help='Reuse existing transitions and run the two controlled classification ablations.')
    parser.add_argument('--no-transition-structuring-only', action='store_true', help='Run only the w/o Transition Structuring ablation using operation evidence and plain label names/glosses.')
    parser.add_argument('--no-registry-guidance-only', action='store_true', help='Reuse existing structured transitions and run only the w/o Registry Guidance ablation.')
    parser.add_argument('--text-only-flat-labels-only', action='store_true', help='Run only the text-only flat-label ablation using operation evidence and the action ID/name output vocabulary.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('-v', '--verbose', action='store_true')
    return parser

def main() -> int:
    args = build_parser().parse_args()
    if args.workers < 1:
        raise SystemExit('--workers must be positive')
    exclusive_modes = sum((bool(value) for value in (args.prediction_only, args.ablations_only, args.no_transition_structuring_only, args.no_registry_guidance_only, args.text_only_flat_labels_only)))
    if exclusive_modes > 1:
        raise SystemExit('--ablations-only, --no-transition-structuring-only, --no-registry-guidance-only, and --text-only-flat-labels-only are mutually exclusive')
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format='%(asctime)s %(levelname)s %(threadName)s %(message)s')
    required = [args.source, args.registry]
    if not args.prediction_only:
        required.append(args.gold)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f'missing inputs: {missing}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    registry = json.loads(args.registry.read_text(encoding='utf-8'))
    manifest_path = args.output_dir / 'evaluation_manifest.jsonl'
    if args.rebuild_manifest or not manifest_path.exists():
        manifest = build_prediction_manifest(args.source) if args.prediction_only else build_manifest(args.source, args.gold, registry)
        write_jsonl(manifest_path, manifest)
    else:
        manifest = read_jsonl(manifest_path)
    system, name_by_id = registry_system(registry)
    metadata = {'method': 'text_only_flat_labels' if args.text_only_flat_labels_only else 'no_transition_structuring' if args.no_transition_structuring_only else 'no_registry_guidance' if args.no_registry_guidance_only else 'controlled_classification_ablations' if args.ablations_only else 'two_stage_transition_then_registry_classification', 'model': args.model, 'thinking': args.thinking, 'workers': args.workers, 'timeout': args.timeout, 'max_retries': args.max_retries, 'replicate_id': args.replicate_id, 'seed': None, 'seed_control': 'not_supported_by_deepseek_chat_api_thinking_mode', 'zero_shot': True, 'manifest_size': len(manifest), 'registered_action_count': len(registry['actions']), 'output_label_count_including_reject': len(name_by_id), 'input_sha256': {'source': sha256_file(args.source), 'gold': None if args.prediction_only else sha256_file(args.gold), 'registry': sha256_file(args.registry)}}
    (args.output_dir / 'run_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.dry_run:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return 0
    api_key = os.getenv('ONLINE_API_KEY') or os.getenv('DEEPSEEK_API_KEY')
    if not api_key:
        raise SystemExit('missing ONLINE_API_KEY or DEEPSEEK_API_KEY')
    client = CompatibleChatClient(api_key=api_key, base_url=args.base_url, model=args.model, timeout=args.timeout, max_retries=args.max_retries, thinking=args.thinking)
    if args.text_only_flat_labels_only:
        text_system, text_names = text_only_flat_labels_system(registry)
        text_manifest = manifest[:1] if args.preflight_only else manifest
        stats = run_ablation_mode('text_only_flat_labels', text_manifest, args.output_dir, client, args.workers, text_system, text_names)
        if args.preflight_only:
            print(json.dumps({'preflight': stats}, ensure_ascii=False, indent=2))
            return 0 if stats['processed'] == 1 and stats['failed'] == 0 else 3
        metrics = evaluate(manifest, read_jsonl(args.output_dir / 'predictions_text_only_flat_labels.jsonl'), text_names)
        (args.output_dir / 'text_only_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
        report = ['# Text-only LLM ablation', '', 'Input: operation evidence plus the flat action ID/name output vocabulary.', 'No structured transition, Registry definitions, name-derived glosses, signatures, boundaries, hierarchy, confusable-action guidance, source text, or examples are provided.', '', '| Coverage | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | UNMAPPED |', '|---:|---:|---:|---:|---:|---:|---:|', f"| {metrics['prediction_coverage']:.4f} | {metrics['accuracy']:.4f} | {metrics['macro_precision']:.4f} | {metrics['macro_recall']:.4f} | {metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | {metrics['unmapped_predictions']} |"]
        (args.output_dir / 'TEXT_ONLY_REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
        print(json.dumps({'run': stats, 'metrics': {key: value for key, value in metrics.items() if key != 'per_label'}}, ensure_ascii=False, indent=2))
        return 0 if stats['failed'] == 0 else 3
    if args.no_transition_structuring_only:
        strict_system, strict_names = no_transition_structuring_system(registry)
        stats = run_ablation_mode('no_transition_structuring', manifest, args.output_dir, client, args.workers, strict_system, strict_names)
        metrics = evaluate(manifest, read_jsonl(args.output_dir / 'predictions_no_transition_structuring.jsonl'), strict_names)
        (args.output_dir / 'strict_direct_text_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
        report = ['# Strict w/o Transition Structuring', '', 'Input: operation evidence plus frozen action IDs/names and plain name-derived glosses.', 'No structured transition, transition terminology, signatures, field matching rules, decision boundaries, confusable-action guidance, source text, or examples are provided.', '', '| Coverage | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | UNMAPPED |', '|---:|---:|---:|---:|---:|---:|---:|', f"| {metrics['prediction_coverage']:.4f} | {metrics['accuracy']:.4f} | {metrics['macro_precision']:.4f} | {metrics['macro_recall']:.4f} | {metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | {metrics['unmapped_predictions']} |"]
        (args.output_dir / 'STRICT_DIRECT_TEXT_REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
        print(json.dumps({'run': stats, 'metrics': {key: value for key, value in metrics.items() if key != 'per_label'}}, ensure_ascii=False, indent=2))
        return 0 if stats['failed'] == 0 else 3
    if args.no_registry_guidance_only:
        transition_path = args.output_dir / 'state_transitions.jsonl'
        if not transition_path.exists():
            raise SystemExit('--no-registry-guidance-only requires existing state_transitions.jsonl in --output-dir')
        flat_system, flat_names = flat_label_system(registry)
        stats = run_ablation_mode('no_registry_guidance', manifest, args.output_dir, client, args.workers, flat_system, flat_names)
        metrics = evaluate(manifest, read_jsonl(args.output_dir / 'predictions_no_registry_guidance.jsonl'), flat_names)
        (args.output_dir / 'no_registry_guidance_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
        report = ['# w/o Registry Guidance', '', 'Input: operation evidence plus the structured state transition and the flat action ID/name output vocabulary.', 'No Registry definitions, decision boundaries, confusable-action guidance, hierarchy, or labeled examples are provided.', '', '| Coverage | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | UNMAPPED |', '|---:|---:|---:|---:|---:|---:|---:|', f"| {metrics['prediction_coverage']:.4f} | {metrics['accuracy']:.4f} | {metrics['macro_precision']:.4f} | {metrics['macro_recall']:.4f} | {metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | {metrics['unmapped_predictions']} |"]
        (args.output_dir / 'NO_REGISTRY_GUIDANCE_REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
        print(json.dumps({'run': stats, 'metrics': {key: value for key, value in metrics.items() if key != 'per_label'}}, ensure_ascii=False, indent=2))
        return 0 if stats['failed'] == 0 else 3
    if args.ablations_only:
        transition_path = args.output_dir / 'state_transitions.jsonl'
        full_prediction_path = args.output_dir / 'predictions_full.jsonl'
        if not transition_path.exists() or not full_prediction_path.exists():
            raise SystemExit('--ablations-only requires existing state_transitions.jsonl and predictions_full.jsonl in --output-dir')
        direct_system, direct_names = direct_registry_system(registry)
        flat_system, flat_names = flat_label_system(registry)
        ablation_stats = {'direct_canonicalization': run_ablation_mode('direct_canonicalization', manifest, args.output_dir, client, args.workers, direct_system, direct_names), 'no_registry_guidance': run_ablation_mode('no_registry_guidance', manifest, args.output_dir, client, args.workers, flat_system, flat_names)}
        modes = ('full', 'direct_canonicalization', 'no_registry_guidance')
        results = {mode: evaluate(manifest, read_jsonl(args.output_dir / f'predictions_{mode}.jsonl'), direct_names) for mode in modes}
        (args.output_dir / 'ablation_metrics.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        write_ablation_report(args.output_dir, results)
        print(json.dumps({'run': ablation_stats, 'metrics': results}, ensure_ascii=False))
        return 0 if all((value['failed'] == 0 for value in ablation_stats.values())) else 3
    preflight = run_transitions(manifest[:1], args.output_dir, client, 1)
    if not read_jsonl(args.output_dir / 'state_transitions.jsonl'):
        raise SystemExit(f'transition preflight failed: {preflight}')
    if args.preflight_only:
        print(json.dumps({'preflight': preflight}, ensure_ascii=False, indent=2))
        return 0
    stats = {'preflight': preflight, 'transition': run_transitions(manifest, args.output_dir, client, args.workers)}
    stats['classification'] = run_classification(manifest, args.output_dir, client, args.workers, system, name_by_id)
    if args.prediction_only:
        summary = {'run': stats, 'prediction_only': True, 'manifest_size': len(manifest), 'metrics': None}
        (args.output_dir / 'prediction_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if stats['transition']['failed'] == 0 and stats['classification']['failed'] == 0 else 3
    metrics = evaluate(manifest, read_jsonl(args.output_dir / 'predictions_full.jsonl'), name_by_id)
    (args.output_dir / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    write_report(args.output_dir, metrics)
    summary = {'run': stats, 'metrics': {key: value for key, value in metrics.items() if key != 'per_label'}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if stats['transition']['failed'] == 0 and stats['classification']['failed'] == 0 else 3
if __name__ == '__main__':
    raise SystemExit(main())
