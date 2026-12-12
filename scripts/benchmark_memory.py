"""Fixed diagnostic memory retrieval, with actual optional local BGE inference.

The assistant-authored fixture is not a public benchmark or user conversation.
No model download or hosted inference is performed by this command.
"""
import argparse
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import time
import uuid
from contextlib import closing
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from memory.embeddings import BGEEmbedder, HashEmbedder
from memory.episodic_memory import EpisodicMemory


def validate_fixture(data):
    facts, queries = data['facts'], data['queries']
    if not facts or not queries or len(facts) > 100 or len(queries) > 100:
        raise ValueError('diagnostic fixture must have 1..100 facts and queries')
    seen, active = {}, set()
    for row in facts:
        ident = row['id']
        if ident in seen or not row['text'].strip():
            raise ValueError('duplicate fact ID or empty text')
        previous = row.get('replace_id')
        if previous:
            if previous not in active or not row.get('fact_key') or row['fact_key'] != seen[previous].get('fact_key'):
                raise ValueError('replacement must reference an active preceding fact with the same key')
            active.remove(previous)
        seen[ident] = row
        active.add(ident)
    if len({row['id'] for row in queries}) != len(queries) or any(not row['text'].strip() for row in queries):
        raise ValueError('duplicate query ID or empty query text')
    for row in queries:
        relevant = row['relevant_ids']
        if not relevant or len(set(relevant)) != len(relevant) or not set(relevant) <= active:
            raise ValueError('query relevance must identify unique active facts')
    return active


def retrieval_metrics(ranked_ids, relevant_ids):
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError('duplicate ranked result')
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError('relevant set cannot be empty')
    return {'recall_at_1': len(set(ranked_ids[:1]) & relevant) / len(relevant),
            'recall_at_3': len(set(ranked_ids[:3]) & relevant) / len(relevant),
            'hit_at_1': float(bool(set(ranked_ids[:1]) & relevant)),
            'reciprocal_rank_at_20': next((1 / rank for rank, ident in enumerate(ranked_ids, 1) if ident in relevant), 0.0)}


def evaluate(fixture, embedder, database, fixture_hash):
    active = validate_fixture(fixture)
    memory = EpisodicMemory(database, embedder, index_backend='faiss')
    saved_ids = {}
    for fact in fixture['facts']:
        # Stable storage IDs make equal-score ordering repeatable across restarts/backends.
        storage_id = uuid.uuid5(uuid.NAMESPACE_URL, fixture_hash + ':' + fact['id'])
        with patch('memory.episodic_memory.uuid.uuid4', return_value=storage_id):
            row = memory.save(fact['text'], fact_key=fact.get('fact_key'), importance=0.5,
                              replace_id=saved_ids.get(fact.get('replace_id')))
        saved_ids[fact['id']] = row['id']
    reverse = {value: key for key, value in saved_ids.items()}
    results = []
    for query in fixture['queries']:
        start = time.perf_counter()
        ranking = memory.search(query['text'], limit=20, decay_per_day=0)
        ids = [reverse[row['id']] for row in ranking]
        results.append({'query_id': query['id'], 'ranked_ids': ids, 'relevant_ids': query['relevant_ids'],
                        'similarities': [row['similarity'] for row in ranking],
                        'latency_seconds': time.perf_counter() - start,
                        **retrieval_metrics(ids, query['relevant_ids'])})
        if not set(ids) <= active:
            raise AssertionError('inactive memory leaked into retrieval')
    restarted = EpisodicMemory(database, embedder, index_backend='faiss')
    for query, result in zip(fixture['queries'], results, strict=True):
        observed = restarted.search(query['text'], limit=20, decay_per_day=0)
        if [reverse[row['id']] for row in observed] != result['ranked_ids']:
            raise AssertionError('ranked IDs changed after SQLite reopen and FAISS reconstruction')
    with closing(sqlite3.connect(database)) as connection:
        total, active_count = connection.execute('SELECT count(*),sum(active) FROM memories').fetchone()
    return {'results': results, 'metrics': {key: sum(row[key] for row in results) / len(results)
            for key in ('recall_at_1', 'recall_at_3', 'hit_at_1', 'reciprocal_rank_at_20')},
            'queries': len(results), 'stored_facts': total, 'active_facts': active_count,
            'restart_identical_rankings': True, 'inactive_facts_excluded': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path('tests/fixtures/semantic_memory_cases.json'))
    parser.add_argument('--backend', choices=['hash', 'bge'], required=True)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--model-id', default='BAAI/bge-small-zh-v1.5')
    parser.add_argument('--revision')
    parser.add_argument('--query-instruction', default='')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or args.work_dir.exists() or args.work_dir.is_symlink():
        parser.error('output and work-dir must be new to preserve evidence')
    if args.query_instruction and args.backend != 'bge':
        parser.error('query instruction is supported only for the BGE backend')
    fixture_bytes = args.fixture.read_bytes()
    fixture = json.loads(fixture_bytes)
    validate_fixture(fixture)
    fixture_hash = hashlib.sha256(fixture_bytes).hexdigest()
    model_start = time.perf_counter()
    if args.backend == 'bge':
        if not args.model_path or not args.model_path.is_dir() or not args.revision:
            parser.error('BGE requires existing local weights and a recorded revision')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(0)
        embedder = BGEEmbedder(str(args.model_path), revision=args.revision, query_instruction=args.query_instruction)
        if str(embedder.model.device) != 'cpu':
            raise RuntimeError('diagnostic profile requires CPU')
    else:
        embedder = HashEmbedder()
    load_seconds = time.perf_counter() - model_start
    args.work_dir.mkdir(parents=True)
    report = evaluate(fixture, embedder, args.work_dir / 'memories.sqlite', fixture_hash)
    report.update(recorded_utc=datetime.now(UTC).isoformat(), backend=args.backend,
                  fixture_sha256=fixture_hash, model=args.model_id if args.backend == 'bge' else embedder.name,
                  revision=args.revision if args.backend == 'bge' else None, dimension=embedder.dimension,
                  query_instruction=args.query_instruction, document_instruction='',
                  python=platform.python_version(), platform=platform.system(),
                  seed=0 if args.backend == 'bge' else None,
                  device='cpu', torch_threads=2 if args.backend == 'bge' else None,
                  load_seconds=load_seconds, source_git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                                 [Path('scripts/benchmark_memory.py'), Path('memory/embeddings.py'), Path('memory/episodic_memory.py')]},
                  source_worktree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
                  environment={name: version(name) for name in ['numpy', 'faiss-cpu'] +
                               (['torch', 'transformers', 'sentence-transformers'] if args.backend == 'bge' else [])},
                  controls='All importance=0.5; decay_per_day=0; deterministic storage IDs; passages unprefixed; query instruction recorded separately.',
                  limitations=['Assistant-authored development fixture, not an independent benchmark or user data.',
                               'Actual BGE execution only when backend=bge; hash baseline is lexical, not semantic.',
                               'The hash test backend does not segment Chinese words and is not a competitive lexical/BM25 baseline.',
                               'Restart reconstructs FAISS from persisted SQLite vectors using the same loaded embedder.',
                               'Not VLM inference, CLIP validation, training, or proof of general retrieval quality.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({'output': str(args.output), 'metrics': report['metrics'], 'restart_identical_rankings': True}))


if __name__ == '__main__':
    main()
