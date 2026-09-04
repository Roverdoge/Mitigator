from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.cluster import HDBSCAN
ROOT = Path(__file__).resolve().parents[1]
OFFLINE_ROOT = ROOT / 'src' / 'offline'
sys.path.insert(0, str(OFFLINE_ROOT))
from clustering import FIELDS
from clustering import dataset_fingerprint

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def load_features(rows: list[dict[str, Any]], embedding_dir: Path) -> np.ndarray:
    fingerprint = dataset_fingerprint(rows)
    matrices = [np.asarray(np.load(embedding_dir / f'embedding_{field}_{fingerprint}.npy', mmap_mode='r'), dtype=np.float32) for field in FIELDS]
    features = np.concatenate(matrices, axis=1)
    features /= np.float32(math.sqrt(len(FIELDS)))
    return features

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'data/offline_operations.jsonl')
    parser.add_argument('--embedding-dir', type=Path, default=ROOT / 'output/offline/embeddings')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output/euclidean')
    parser.add_argument('--variant', choices=('fixed', 'tuned'), default='fixed')
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    features = load_features(rows, args.embedding_dir)
    config = {'min_cluster_size': 50, 'min_samples': 1, 'cluster_selection_epsilon': 0.035} if args.variant == 'fixed' else {'min_cluster_size': 30, 'min_samples': 3, 'cluster_selection_epsilon': 0.3}
    model = HDBSCAN(**config, cluster_selection_method='eom', algorithm='brute', allow_single_cluster=False, n_jobs=-1)
    labels = model.fit_predict(features)
    output = args.output_dir / args.variant
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'assignments.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
        for row, label in zip(rows, labels):
            stream.write(json.dumps({'operation_uid': row['operation_uid'], 'cluster_id': int(label)}, ensure_ascii=False) + '\n')
    print(output / 'assignments.jsonl')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
