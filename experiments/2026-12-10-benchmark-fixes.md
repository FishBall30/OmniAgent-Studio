# Benchmark protocol and pairing fixes — 2026-12-10

These are real local reproductions of benchmark accounting defects. The streams,
model outputs, and clocks are controlled test doubles; **no real VLM inference,
GPU execution, network API call, or speed claim** belongs to this experiment.
Base Git HEAD before edits: `9064034fa5c654c7f85bfe2cf98a4f8babff7808`.

## Observed failures before the changes

1. Running the actual API benchmark `main()` with a stream containing one
   `partial text` chunk, no terminal `finish_reason`, and a clean stream close
   returned exit code 0, `status=ok`, and `successful=1`. The output had no token
   usage. Closing a connection did not establish a completed model response.
2. Running the actual native benchmark `main()` with a fake generation containing
   only one EOS token produced `answer=""`, `completion_tokens=1`, and
   `first_nonempty_text_seconds=null`, yet returned exit code 0 and `status=ok`.
   The API benchmark classifies an answer without text as empty, so the two
   successful-request populations were inconsistent.
3. Calling `compare()` on the same declared two-request manifest with only `q1`
   successful in native and only `q2` successful in API returned native 0.1-second
   and API 10-second medians as a side-by-side comparison. There were no common
   successful requests. Identical input hashes did not ensure paired observations.

## Resulting behavior

- The API run records terminal reason, partial/full text, truncated status, usage,
  elapsed time and status counts. A missing terminal event becomes `incomplete`;
  an unsupported finish reason remains unsuccessful. Nonblank responses ending
  in `stop` or the configured token budget (`length`) are protocol-successful;
  the latter are explicitly `truncated=true`, not asserted to be complete answers.
- Native output preserves EOS token counts and first-token observations while
  treating blank decoded answers as `empty`. The final EOS/max-token/other stop
  condition and truncated flag are recorded separately from content success.
- Comparison validates unique result IDs, complete matching ID coverage and
  success-count consistency. Latency medians use only IDs successful on both
  sides. Unmatched successes and failures remain listed. An empty intersection
  yields `no_common_success` and null paired latencies. Full-run throughput stays
  explicitly separate from the matched subset; no speedup ratio is invented.

## Validation

Actual local commands, from the repository root in the existing CPU environment:

```text
python -m pytest -q tests/test_benchmark_timing.py tests/test_benchmark_completion.py
...............                                                          [100%]
15 passed in 0.48s

python -m ruff check scripts/benchmark.py scripts/benchmark_transformers.py scripts/compare_benchmarks.py tests/test_benchmark_timing.py tests/test_benchmark_completion.py
All checks passed!
```

Ten added test cases cover missing terminal events, blank content, bounded-output
termination, content filtering, EOS-only generation, normal generation, disjoint
success sets, matched subsets and invalid result coverage. Existing historical
reports were not rewritten; the coordinating agent records the integrated suite.

## Integration follow-up — 2026-12-11

The first integrated suite returned 45 passed / 1 failed: the existing local HTTP
contract test received a 502 through the workstation proxy. The failed output is
retained in `history/validation-20261210-loopback-502.json`. The adapter now accepts
an optional HTTP client; the local contract test injects `httpx.Client(trust_env=False)`
and a dummy key, and deliberately sets unusable proxy variables to verify isolation.
The production default still honors its normal transport configuration. No system
proxy settings were changed. Client cleanup also runs when an assertion fails.

On 2026-12-11, `python -m scripts.validate` completed with **46 passed in 3.99s**
and Ruff passed. The current `validation.json` contains the exact source hashes;
the preceding committed 34-test report is retained in `history/validation-9064034.json`.
The local semantic SQLite files are ignored and are not part of the public evidence.

A final review reproduced another evidence-loss case: passing the native report
as `compare_benchmarks --output` overwrote that input. All three benchmark entry
points now reject existing output files (including symlinks) before backend work,
and use exclusive file creation. Three new regressions verify unchanged original
bytes and that no backend starts. Final integrated validation on 2026-12-11:
**49 passed in 2.41s**, Ruff passed. The preceding 46-test snapshot is retained in
`history/validation-20261211-before-output-guard.json`.

Source SHA256 at this validation:

| File | SHA256 |
|---|---|
| `scripts/benchmark.py` | `14c86f39a802861b494507c3ce529bf7c22cd4bbbbc52bb2a0f03c2f234f1ed9` |
| `scripts/benchmark_transformers.py` | `4a8a01d87dac481138c968a4920ad547aa50eb95f097a99ee523513d0adc3f67` |
| `scripts/compare_benchmarks.py` | `4f34f2c4de1831fd1a9245e23e25ee2ddd76c124519e7870443fe4281e8db053` |
| `tests/test_benchmark_completion.py` | `0678de087d8b64028f129422d3d9ce2efa7879566a4c608c27c482a70894a655` |
