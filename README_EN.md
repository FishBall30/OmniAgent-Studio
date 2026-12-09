# OmniAgent-Studio

[中文](README.md) · [Model card](MODEL_CARD.md) · [Experiment log](experiments/2026-12-09.md)

A local multimodal assistant with bounded tool execution, persistent assets, four-turn working memory and SQLite-backed FAISS retrieval. It exposes six tools: image cropping, video frame seeking, finite arithmetic, memory search/save and original-image recall.

**Evidence status:** local tools and an explicitly scripted controller have been executed. The demo is not a VLM accuracy or vLLM throughput result. Live model serving, BGE/CLIP retrieval quality and GPU end-to-end evaluation remain unverified.

```bash
pip install -r requirements.txt
python -m scripts.demo --output artifacts/demo
python app.py --mode offline
```

Use a Python 3.12 virtual environment. Open `http://127.0.0.1:7860` and select **Run assistant**. The offline fixture really runs a crop, arithmetic, memory save and retrieval. Its answers are scripted and prominently labeled. Images uploaded by users are only supported in live mode.

![Actual browser screenshot of the verified offline demo](artifacts/demo/gradio-demo.jpg)

![Actual crop from local scripted demo](artifacts/demo/actual-crop.png)

Architecture: user assets → content-addressed store → bounded JSON controller → validated tools → actual image feedback / finite arithmetic / persistent memory → answer with checkable evidence. A maximum of five tool steps, duplicate-call detection, schema error feedback and request time limits keep the controller bounded.

Facts are unverified candidates. Similarity above 0.88 reports a possible duplicate without overwriting it; replacement requires an explicit matching fact key and previous record ID, preserving historical versions. The default embedding is a clearly labeled lexical hash fixture. Optional BGE and CLIP backends use separate embedding spaces and late score fusion. The SQLite embedding signature prevents accidental reuse with incompatible models. FAISS is not silently replaced; the NumPy backend must be explicitly selected.

For a live local model, install vLLM in an independent Linux/CUDA environment, set `MODEL_PATH`, and run `bash scripts/serve_vllm.sh`. In the UI environment, set `VLLM_BASE_URL` and run `python -m scripts.live_smoke`, then `python app.py --mode live`. The client uses JSON-mode OpenAI-compatible Chat Completions and sends generated crops as real image data URLs on the next request. No hidden chain-of-thought is requested.

Optional semantic mode: install `requirements-semantic.txt`, download pinned model snapshots, set `BGE_MODEL_PATH` and optionally `CLIP_MODEL_PATH`, and run `python app.py --mode live --semantic --data-root .local/semantic`. Record model licenses, revisions and actual dependency versions. These optional integrations have not been model-tested locally.

Validation: install `requirements-dev.txt`, run `ruff check .` and `pytest -q`. Benchmark actual streaming API requests with `python -m scripts.benchmark requests.jsonl --output artifacts/benchmarks/vllm.json`. Record first nonempty content TTFT, failed requests, concurrency, warmup, cache conditions and actual output-token usage. Scripted elapsed time is not model latency.

This is a single-user local research demo, not a production multi-tenant service. The Dockerfile is supplied but was not built locally. Video timestamps use frame index divided by nominal FPS; variable-frame-rate sources require PTS verification. Asset and tool budgets are enforced, but media decoding is not isolated in an operating-system sandbox. See the Chinese README for exact limits and reproducible commands.

The request deadline is cooperative. Results are checked after backend/tool completion, before accepting an answer and before returning; late results are discarded instead of reported as successful. This cannot forcibly interrupt a stuck C decoder or a non-cooperative tool. Writes completed before timeout may persist and are flagged in the trace; timeout is not an automatic rollback.
