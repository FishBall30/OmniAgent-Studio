# Real CPU BGE memory diagnostic — 2026-12-10

The existing BGE adapter and SQLite/FAISS memory were exercised with actual local `BAAI/bge-small-zh-v1.5` weights, revision `7999e1d3359715c523056ef9478215996d62a620`. This is text embedding inference, not VLM inference, CLIP, or training. The [official model card](https://huggingface.co/BAAI/bge-small-zh-v1.5/blob/7999e1d3359715c523056ef9478215996d62a620/README.md) identifies the model and MIT license. [Downloaded file hashes](2026-12-10-bge-source.json) include the 95,827,648-byte safetensors file and its matching upstream LFS SHA256. Weights stay outside Git.

The first bounded download stopped after 180 seconds with a partial file; [that failure](2026-12-10-bge-download-attempt-1.json) is preserved. A second bounded attempt resumed the transfer and completed. No hosted model endpoint, paid service, or GPU was used. Available host RAM had risen from the preceding day's approximately 0.4 GiB to approximately 4.12 GiB before inference; this does not establish enough RAM for the planned 3B model.

## Fixed diagnostic protocol

- [Fixture](../tests/fixtures/semantic_memory_cases.json): 12 assistant-authored facts, one explicit version replacement, 11 final active facts, and 8 queries. The fixture was fixed before observing either backend's output. It contains no real user conversation and is not a benchmark or human-labelled corpus.
- All memories use importance 0.5 and zero temporal decay. Stable generated storage IDs prevent arbitrary UUID tie ordering. Queries and documents are unprefixed, matching the current adapter behavior. The model card recommends query instructions for some retrieval tasks; this run did not evaluate that alternative.
- Each backend inserts records through the real `EpisodicMemory.save`, searches a real FAISS IndexFlatIP, reopens SQLite, reconstructs FAISS, and checks identical ranked IDs. The retired memory never reappears. Reopening uses the same loaded embedder; this is not a separate cold-process model reload.
- All eight queries remain in metric denominators. Reports retain the entire ranking and scores, including the miss. Recall divides by the number of relevant facts. Reciprocal rank is truncated at the top 20.

| Backend | Recall@1 | Recall@3 | MRR@20 | Reopen ranking |
| --- | ---: | ---: | ---: | --- |
| Hash test backend | 0/8 | 2/8 | 0.2160 | Identical |
| Actual BGE CPU | 7/8 | 8/8 | 0.9375 | Identical |

Reports: [hash](2026-12-10-memory-hash.json), [BGE](2026-12-10-memory-bge.json). The hash backend has no Chinese word segmentation and is not a competitive lexical/BM25 baseline. Its environment also differs from the isolated BGE environment. These numbers diagnose this fixed fixture; they do not support a general accuracy improvement or a performance-speedup claim.

**Preserved failure:** `clip_leakage` asks about splitting a recording into learning/examination segments. BGE ranked the deletion-policy fact first (cosine 0.5445) and the relevant asset-group split fact second (0.5130). The relevance label and phrasing were not changed after this observation. Semantic similarity alone is not a guarantee of correct retrieval or contradiction detection.

## Reproduction

Use an isolated CPU semantic environment with `requirements-semantic-cpu.txt` and a separately installed, platform-matched CPU Torch/torchvision pair. The actual Windows run inherited Torch 2.15.0+cpu / torchvision 0.29.2+cpu; a clean environment reinstall has not been validated. Do not mix this profile with the Gradio environment. Download the pinned model's JSON/TXT files, `model.safetensors`, and `README.md` from its official repository before running; the evaluator itself runs offline.

```bash
python -m scripts.benchmark_memory --backend hash --work-dir artifacts/semantic-memory/new-hash --output artifacts/new-hash.json
python -m scripts.benchmark_memory --backend bge --model-path /path/to/pinned/bge-small-zh-v1.5 --revision 7999e1d3359715c523056ef9478215996d62a620 --work-dir artifacts/semantic-memory/new-bge --output artifacts/new-bge.json
```

Both output and work directory must be new. The recorded execution used `artifacts/semantic-memory/20261210-hash` and `20261210-bge`, with a 120-second subprocess limit for the BGE run. Report files preserve fixture/source hashes, environment, model revision, and the pre-commit Git state.
