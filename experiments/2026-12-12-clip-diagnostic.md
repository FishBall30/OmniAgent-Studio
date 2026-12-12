# CLIP CPU engineering diagnostic — 2026-12-12

The existing `CLIPEmbedder` loaded actual pretrained weights and encoded two images and four English descriptions on CPU. Both expected descriptions ranked first. **This is a two-image integration diagnostic, not a retrieval quality benchmark, OCR result, VLM reasoning result, or training result.** The images and labels were selected after visual inspection by the assistant.

## Frozen protocol and execution

- Model: `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- License/source references: the [official OpenAI CLIP repository](https://github.com/openai/CLIP) includes the [MIT License](https://github.com/openai/CLIP/blob/main/LICENSE); the fixed Hugging Face model card is linked below. The Hugging Face card metadata does not itself declare a separate license field. This repository publishes diagnostic code and measurements, not model weights or source imagery.
- The [fixed fixture](../tests/fixtures/clip_diagnostic.json) was saved at `2026-12-12T01:55:53Z`, before inference at `01:57:29Z`. Its SHA256 is `11c0a4636e24e4141db96d5604675caaba6eba5a13732f6572ddc1a29ecd7cfe`. Candidates, expected labels and image hashes were not edited after seeing outputs.
- Download used official Hugging Face files, with a 180-second subprocess deadline. It finished in 54.625 seconds. `pytorch_model.bin` is 605,247,071 bytes and its SHA256 matches upstream LFS: `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`. Every downloaded model/configuration file has a size and SHA256 in the [source record](2026-12-12-clip-download.json); the [download log](2026-12-12-clip-download.log) retains the HTTP fallback message.
- Runtime used the isolated `requirements-semantic-cpu.txt` environment, CPU Torch 2.15.0, Transformers 4.51.3, NumPy 1.26.4 and Pillow 11.2.1, with two Torch threads. No dependencies were changed, and no GPU or paid endpoint was used.
- All model files were rehashed before loading. Offline flags were enabled. The external execution supervisor enforced a 120-second limit; the process finished with exit code 0 in 14.063 seconds. This includes verification, imports, model loading and repeated encodings, so it is **not** a service-latency benchmark.

| Image | Highest-ranked description | Cosine | Runner-up | Expected rank |
|---|---|---:|---|---:|
| Self-authored synthetic bar chart | Two colored vertical bars on a white background | 0.237836 | City street, 0.139189 | 1 |
| One NASA lunar-animation frame | Gray cratered lunar surface under a black sky | 0.293196 | Bar chart, 0.139198 | 1 |

All four candidates and scores are in the [raw report](2026-12-12-clip-diagnostic.json). All image/text vectors have 512 dimensions and approximately unit L2 norm. Re-encoding each image produced vectors equal within the fixed numerical tolerance. The [execution record](2026-12-12-clip-execution.json) preserves the actual command, stdout, stderr, timestamps and exit code. Transformers warned that a future version changes the default image processor; this run used the current slow processor, and that warning is retained.

## Reproduction

First obtain the exact official model files listed in the source record, using `huggingface_hub.hf_hub_download` with the fixed revision. Weights remain outside the public repository. Prepare the demo chart with `python -m scripts.demo`; the NASA frame is from the independently acquired [NASA pilot and extraction record](https://github.com/FishBall30/OmniTune-VLM/blob/main/experiments/2026-12-09-real-video-pilot.json), credited to NASA Scientific Visualization Studio. The diagnostic rejects changed image bytes; if an image is regenerated differently, create a new fixture version and report that difference rather than editing the frozen record.

```powershell
python -m scripts.benchmark_clip --model-path ../.local/models/clip-vit-base-patch32 --source-report experiments/2026-12-12-clip-download.json --image synthetic_chart=artifacts/demo/synthetic-chart.png --image nasa_moon=../OmniTune-VLM/data/raw/video_pilot_nasa_20261209/preview_frames/frame_00000000.jpg --output experiments/clip-new-run.json
```

The output path must be new. Run with an external 120-second deadline when reproducing the recorded bounded protocol; the CLI itself does not launch a watchdog. A changed model file, image hash, duplicate ID or mismatched candidate label fails before inference.

## Limits

The [official model card](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/README.md) describes English-language scope and task-specific limitations. This diagnostic did not evaluate Chinese queries, fusion with BGE, FAISS/SQLite persistence of CLIP vectors, video understanding, numerical chart reading, or independent real-world retrieval quality. The `0.7*BGE + 0.3*CLIP` fusion coefficients remain unvalidated; normalized cosine scores alone do not establish cross-model calibration. No images entered the frozen training partitions.
