# Application / model card

This repository is an application, not a newly trained model release. Code license: Apache-2.0. No pretrained weights or third-party dataset payloads are redistributed.

| Field | Current state |
|---|---|
| Intended base model | Qwen/Qwen2.5-VL-3B-Instruct or a verified OmniTune merged export |
| Serving adapter | OpenAI-compatible Chat Completions, multimodal data URLs, JSON decision envelope |
| Training data | No training performed by this application repository |
| Local demo data | Repository-generated synthetic chart with explicitly known values 120 and 150 |
| Default retrieval | Lexical hash fixture + actual FAISS inner-product index; not semantic retrieval |
| Optional retrieval | BGE text plus CLIP image/text cosine late fusion; weights require separate license/revision checks |
| Local hardware | Windows CPU tool tests; target GPU service is separately validated |
| GPU requirement | Depends on checkpoint, precision, image/token limits and concurrent load; no measured requirement yet |
| Model-quality metrics | Not yet measured; do not infer quality from scripted demo/test counts |
| Persistent data | Local session assets and SQLite records under `.local/`, excluded from Git |

Intended use: interview preparation, tool orchestration study and local demonstrations using authorized images/videos. Not intended for medical, legal, safety-critical or autonomous high-impact decisions. Visible facts and retrieved memories can be wrong; model outputs must be checked against original assets. The arithmetic evaluator is a restricted expression interpreter, not a general Python sandbox.

Evaluation gate before claiming a working VLM application: run `scripts.live_smoke`, inspect crops and model answers, replay at least20 independent authorized image/video requests including unreadable images, absent objects, calculation errors, memory corrections and malicious instructions embedded in images. Record failures and the actual model/environment revisions. Do not report scripted fixtures as model successes.
