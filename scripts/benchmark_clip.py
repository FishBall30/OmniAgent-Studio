"""Offline, fixed-image CLIP engineering diagnostic; not a quality benchmark."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np


def verify_fixture(fixture, images):
    candidates = fixture['candidates']
    entries = fixture['images']
    candidate_ids = {row['id'] for row in candidates}
    image_ids = {row['id'] for row in entries}
    if not 2 <= len(candidates) <= 32 or len(candidate_ids) != len(candidates):
        raise ValueError('expected 2..32 unique candidates')
    if not 1 <= len(entries) <= 16 or len(image_ids) != len(entries) or image_ids != set(images):
        raise ValueError('image IDs must exactly match the unique fixture entries')
    for row in candidates:
        if not row['text'].strip():
            raise ValueError('candidate text cannot be empty')
    for row in entries:
        if row['expected_candidate'] not in candidate_ids:
            raise ValueError('unknown expected candidate')
        if hashlib.sha256(images[row['id']].read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('image hash differs from frozen fixture')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path('tests/fixtures/clip_diagnostic.json'))
    parser.add_argument('--image', action='append', required=True, help='fixture_id=local_path')
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--source-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('output must be new to preserve evidence')
    pairs = [value.split('=', 1) for value in args.image]
    if any(len(pair) != 2 for pair in pairs) or len({pair[0] for pair in pairs}) != len(pairs):
        parser.error('image arguments must contain unique IDs followed by =path')
    images = {ident: Path(path) for ident, path in pairs}
    fixture_bytes = args.fixture.read_bytes()
    fixture = json.loads(fixture_bytes)
    verify_fixture(fixture, images)
    source = json.loads(args.source_report.read_bytes())
    controls = fixture['controls']
    if source['status'] != 'completed' or source['revision'] != controls['revision'] or source['model'] != controls['model']:
        raise ValueError('source report does not match the frozen model')
    for name, expected in source['files'].items():
        path = args.model_path / name
        if not path.is_file() or path.stat().st_size != expected['bytes']:
            raise ValueError('local model file missing or wrong size')
        with path.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != expected['sha256']:
                raise ValueError('model file hash mismatch')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch

    from memory.embeddings import CLIPEmbedder
    torch.set_num_threads(controls['torch_threads'])
    started = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    embedder = CLIPEmbedder(str(args.model_path), revision=controls['revision'])
    if str(embedder.model.device) != 'cpu':
        raise RuntimeError('CPU diagnostic required')
    load_seconds = time.perf_counter() - start
    texts = np.stack([embedder.encode(row['text']) for row in fixture['candidates']])
    rows = []
    for entry in fixture['images']:
        begin = time.perf_counter()
        vector = embedder.encode_image(str(images[entry['id']]))
        scores = texts @ vector
        indices = np.argsort(-scores, kind='stable')
        ranking = [{'id': fixture['candidates'][int(i)]['id'], 'cosine': float(scores[i])} for i in indices]
        rank = next(i + 1 for i, row in enumerate(ranking) if row['id'] == entry['expected_candidate'])
        repeated = embedder.encode_image(str(images[entry['id']]))
        if not np.allclose(vector, repeated, rtol=1e-6, atol=1e-7):
            raise AssertionError('repeated image encoding is inconsistent')
        rows.append({'image_id': entry['id'], 'image_sha256': entry['sha256'], 'ranking': ranking,
                     'expected_candidate': entry['expected_candidate'], 'expected_rank': rank,
                     'image_vector_norm': float(np.linalg.norm(vector)),
                     'image_feature_sha256': hashlib.sha256(vector.tobytes()).hexdigest(),
                     'repeat_allclose': True, 'elapsed_seconds_including_repeat': time.perf_counter() - begin})
    report = {'started_utc': started, 'finished_utc': datetime.now(UTC).isoformat(),
              'evidence_tier': 'actual_pretrained_clip_cpu_inference_on_fixed_diagnostic_images',
              'diagnostic_image_count': len(rows),
              'model': controls['model'], 'revision': controls['revision'], 'device': 'cpu',
              'dimension': embedder.dimension, 'load_seconds': load_seconds, 'rows': rows,
              'text_vector_norms': [float(v) for v in np.linalg.norm(texts, axis=1)],
              'expected_candidate_rank_1_count': sum(row['expected_rank'] == 1 for row in rows),
              'fixture_sha256': hashlib.sha256(fixture_bytes).hexdigest(),
              'source_report_sha256': hashlib.sha256(args.source_report.read_bytes()).hexdigest(),
              'source_git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'source_worktree_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
              'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [Path('scripts/benchmark_clip.py'), Path('memory/embeddings.py')]},
              'environment': {name: version(name) for name in ['torch', 'transformers', 'numpy', 'Pillow']},
              'controls': controls, 'limitations': fixture['limitations']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({'rows': rows, 'output': str(args.output)}))


if __name__ == '__main__':
    main()
