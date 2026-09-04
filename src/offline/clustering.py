from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
FIELDS = ('operator', 'namespace', 'target', 'postcondition', 'effect')

def dataset_fingerprint(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps([{key: row[key] for key in ('operation_uid', *FIELDS)} for row in rows], ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]

def validate_weights(weights: dict[str, float]) -> dict[str, float]:
    if set(weights) != set(FIELDS):
        raise ValueError(f'weights must contain exactly {FIELDS}')
    if any((value < 0 for value in weights.values())):
        raise ValueError('field weights must be non-negative')
    total = sum(weights.values())
    if total <= 0:
        raise ValueError('at least one field weight must be positive')
    return {field: float(weights[field]) / total for field in FIELDS}

def field_presence(rows: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    result: dict[str, Any] = {}
    for field in FIELDS:
        values = []
        for row in rows:
            text = str(row.get(field) or '').strip()
            values.append(bool(text))
        result[field] = np.asarray(values, dtype=bool)
    return result

def encode_fields(rows: list[dict[str, Any]], *, model_name: str, batch_size: int, output_dir: Path, reuse: bool) -> dict[str, Any]:
    import numpy as np
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = dataset_fingerprint(rows)
    model = None
    result: dict[str, Any] = {}
    for field in FIELDS:
        cache = output_dir / f'embedding_{field}_{fingerprint}.npy'
        if reuse and cache.exists():
            matrix = np.load(cache, mmap_mode='r')
            if matrix.shape[0] != len(rows):
                raise ValueError(f'cached {field} rows do not match Train data')
        else:
            if model is None:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(model_name)
            texts = [str(row.get(field) or '[MISSING]') for row in rows]
            unique_texts = list(dict.fromkeys(texts))
            print(f'Encoding {field}: {len(unique_texts):,} unique texts / {len(texts):,} rows', flush=True)
            text_to_index = {text: index for index, text in enumerate(unique_texts)}
            unique_matrix = np.asarray(model.encode(unique_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
            inverse = np.fromiter((text_to_index[text] for text in texts), dtype=np.int64, count=len(texts))
            matrix = unique_matrix[inverse]
            np.save(cache, matrix)
        result[field] = matrix
    return result

def compute_transition_distance(field_embeddings: dict[str, Any], presence: dict[str, Any], weights: dict[str, float], *, block_size: int=512, output_path: Path | None=None) -> Any:
    import numpy as np
    normalized_weights = validate_weights(weights)
    if set(field_embeddings) != set(FIELDS) or set(presence) != set(FIELDS):
        raise ValueError(f'embeddings and presence must contain exactly {FIELDS}')
    n_rows = int(field_embeddings[FIELDS[0]].shape[0])
    if n_rows == 0:
        raise ValueError('cannot compute an empty distance matrix')
    for field in FIELDS:
        if field_embeddings[field].shape[0] != n_rows:
            raise ValueError(f'{field} embedding row count differs')
        if len(presence[field]) != n_rows:
            raise ValueError(f'{field} presence row count differs')
    if output_path is None:
        distance = np.empty((n_rows, n_rows), dtype=np.float32)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        distance = np.lib.format.open_memmap(output_path, mode='w+', dtype=np.float32, shape=(n_rows, n_rows))
    for start in range(0, n_rows, block_size):
        stop = min(start + block_size, n_rows)
        numerator = np.zeros((stop - start, n_rows), dtype=np.float32)
        denominator = np.zeros_like(numerator)
        for field in FIELDS:
            weight = normalized_weights[field]
            if weight <= 0:
                continue
            left_present = np.asarray(presence[field][start:stop], dtype=bool)
            right_present = np.asarray(presence[field], dtype=bool)
            valid = left_present[:, None] & right_present[None, :]
            if not np.any(valid):
                continue
            left = np.asarray(field_embeddings[field][start:stop], dtype=np.float32)
            right = np.asarray(field_embeddings[field], dtype=np.float32)
            cosine = left @ right.T
            numerator += weight * cosine * valid
            denominator += weight * valid
        similarity = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        distance[start:stop] = np.clip(1.0 - similarity, 0.0, 2.0)
        for index in range(start, stop):
            distance[index, index] = 0.0
    distance[:] = (distance + distance.T) * np.float32(0.5)
    np.fill_diagonal(distance, 0.0)
    if hasattr(distance, 'flush'):
        distance.flush()
    return distance

def run_hdbscan(distance: Any, config: dict[str, Any]) -> Any:
    from sklearn.cluster import HDBSCAN
    model = HDBSCAN(min_cluster_size=int(config['min_cluster_size']), min_samples=int(config['min_samples']), cluster_selection_epsilon=float(config['cluster_selection_epsilon']), cluster_selection_method=str(config.get('cluster_selection_method', 'eom')), metric='precomputed', allow_single_cluster=False, n_jobs=-1)
    return model.fit_predict(distance)
