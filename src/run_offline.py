from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OFFLINE_ROOT = ROOT / 'src' / 'offline'
sys.path.insert(0, str(OFFLINE_ROOT))
from clustering import compute_transition_distance
from clustering import encode_fields
from clustering import field_presence
from clustering import run_hdbscan

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'data/offline_operations.jsonl')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/offline')
    parser.add_argument('--model', default='BAAI/bge-large-en-v1.5')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--reuse-embeddings', action='store_true')
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    embeddings = encode_fields(rows, model_name=args.model, batch_size=args.batch_size, output_dir=args.output_dir / 'embeddings', reuse=args.reuse_embeddings)
    distance = compute_transition_distance(embeddings, field_presence(rows), {'operator': 0.3, 'namespace': 0.48, 'target': 0.02, 'postcondition': 0.18, 'effect': 0.02}, output_path=args.output_dir / 'distance.npy')
    labels = run_hdbscan(distance, {'min_cluster_size': 50, 'min_samples': 1, 'cluster_selection_epsilon': 0.035, 'cluster_selection_method': 'eom'})
    with (args.output_dir / 'assignments.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
        for row, label in zip(rows, labels):
            stream.write(json.dumps({'operation_uid': row['operation_uid'], 'cluster_id': int(label)}, ensure_ascii=False) + '\n')
    print(json.dumps({'operations': len(rows), 'clusters': len({int(value) for value in labels if value >= 0}), 'coverage': float(np.mean(labels >= 0)), 'output': str(args.output_dir / 'assignments.jsonl')}, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
