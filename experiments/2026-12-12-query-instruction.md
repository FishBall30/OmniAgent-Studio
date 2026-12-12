# BGE query instruction: a measured regression on the development fixture

The fixed Chinese query instruction reduced hit@1 from **7/8 to 6/8** on the same eight assistant-authored development queries. Both arms retained recall@3=8/8. This is a small observed diagnostic, not an independent benchmark or a claim that instructions generally hurt BGE.

## Protocol and actual execution

- [Protocol recorded before both new runs](2026-12-12-query-instruction-protocol.json). The previous 7/8 baseline had already been observed; this comparison is explicitly development work, not a blind test.
- Model: `BAAI/bge-small-zh-v1.5`, revision `7999e1d3359715c523056ef9478215996d62a620`; weights SHA256 `354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026`.
- Fixture SHA256: `b0e90e1a4e135ce60f1a400e3c10d15d36bd969e02c117b83eaad8067f3075df`. Twelve facts, one explicit replacement, eleven active facts. No facts, labels, or queries were edited.
- Fixed model, source hashes, CPU environment, two Torch threads, seed 0, equal importance and no age decay. One fresh SQLite/FAISS store per arm; baseline executed first. No hosted API or paid compute.
- [Pinned model card](https://huggingface.co/BAAI/bge-small-zh-v1.5/blob/7999e1d3359715c523056ef9478215996d62a620/README.md) supplies the Chinese query prefix. Documents remain unprefixed in both arms. This is one fixed instruction, not an answer-specific prompt search.
- Baseline: [raw rankings and environment](2026-12-12-memory-plain.json), [command, timing, exit code and console log](2026-12-12-memory-plain-execution.json).
- Instruction: [raw rankings and environment](2026-12-12-memory-instruct.json), [command, timing, exit code and console log](2026-12-12-memory-instruct-execution.json).

Both commands exited 0; SQLite reopen and FAISS reconstruction preserved all ranked IDs in each arm. Source was uncommitted during measurement, so reports contain the parent commit plus exact source hashes. The code and those immutable reports are committed together afterward.

## Results including regressions

| Arm | hit@1 | recall@3 | MRR@20 |
| --- | --- | --- | --- |
| Empty query instruction | 0.875 (7/8) | 1.0 | 0.9375 |
| Fixed Chinese instruction | 0.750 (6/8) | 1.0 | 0.8750 |

All queries have one relevant fact, so hit@1 equals recall@1 here. MRR is truncated at 20; there are only eleven active candidates.

| Query ID | Relevant rank, plain | Relevant rank, instructed | Observation |
| --- | --- | --- | --- |
| recover_after_restart | 1 | 1 | unchanged first hit |
| refresh_today | 1 | 1 | unchanged first hit |
| clip_leakage | 2 | 2 | `erase_request` remains the incorrect first result |
| small_memory_large_batch | 1 | 1 | unchanged first hit |
| first_visible_output | 1 | 1 | unchanged first hit |
| similar_is_not_same_fact | 1 | 1 | unchanged first hit |
| tuning_split | 1 | 1 | unchanged first hit |
| need_visual_detail | 1 | 2 | `explicit_replacement` overtakes relevant `asset_evidence` |

There are zero first-hit wins, one loss and seven ties. We retain the empty default; the instruction is an opt-in setting for controlled experiments. Eight related queries cannot establish statistical significance or general performance. A separate frozen evaluation set is needed before selecting production retrieval settings. No speed comparison is claimed: execution order and load/cache effects were not controlled for latency, although raw timings remain in the reports.

## Reproduction and configuration

Use the verified semantic CPU environment from `requirements-semantic-cpu.txt` and the fixed local model weights. Choose new output paths and new work directories on every run:

```bash
python -m scripts.benchmark_memory --backend bge --model-path /path/to/bge-small-zh-v1.5 --revision 7999e1d3359715c523056ef9478215996d62a620 --work-dir artifacts/semantic-memory/plain-new --output experiments/plain-new.json
python -m scripts.benchmark_memory --backend bge --model-path /path/to/bge-small-zh-v1.5 --revision 7999e1d3359715c523056ef9478215996d62a620 --query-instruction '为这个句子生成表示以用于检索相关文章：' --work-dir artifacts/semantic-memory/instruct-new --output experiments/instruct-new.json
```

The application reads optional `BGE_QUERY_INSTRUCTION`; absent means empty, preserving the prior behavior. `encode_query` applies it only to query encoding. Stored passages and CLIP's separate text/image space are unchanged. The instruction hash is part of the memory configuration signature. Changing it requires a new store; this conservative guard records the retrieval configuration even though document vectors need not mathematically change. It prevents silently reusing a store with unrecorded retrieval semantics. Do not edit SQLite metadata to bypass the guard.

This experiment validates actual BGE inference and persistence only. It does not execute CLIP, Qwen-VL, SFT, DPO, vLLM, or end-to-end visual reasoning.
