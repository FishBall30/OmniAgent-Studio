"""Native generate streaming benchmark; explicit local weights, no auto-download."""
import argparse
import base64
import io
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from scripts.benchmark_common import TokenArrivalRecorder, environment, load_requests, request_hash


def convert_messages(messages):
    """Convert the exact API content into Qwen processor content without network I/O."""
    converted = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            converted.append({"role": message["role"], "content": content})
            continue
        parts = []
        for item in content:
            if item.get("type") == "text":
                parts.append({"type": "text", "text": item["text"]})
            elif item.get("type") == "image_url":
                url = item["image_url"]["url"]
                if not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")):
                    raise ValueError("native comparison accepts image data URLs only; use the same frame images for video")
                if len(url) > 28_000_000:
                    raise ValueError("encoded image exceeds input budget")
                data = base64.b64decode(url.split(",", 1)[1], validate=True)
                with Image.open(io.BytesIO(data)) as image:
                    if image.width * image.height > 20_000_000:
                        raise ValueError("image exceeds 20 million pixels")
                    parts.append({"type": "image", "image": image.convert("RGB")})
            else:
                raise ValueError("unsupported content; normalize videos to identical timestamped frame images")
        converted.append({"role": message["role"], "content": parts})
    return converted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("requests", type=Path)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", required=True, help="public model identifier; no private local path is recorded")
    parser.add_argument("--revision", required=True, help="actual downloaded model commit, not a floating branch")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-pixels", type=int, default=256*28*28)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output must be a new file; preserve previous evidence")
    if not args.model_path.is_dir() or not 1 <= args.max_output_tokens <= 2048 or not 0 <= args.warmup <= 10:
        parser.error("existing local model directory, output tokens1..2048, warmup0..10 required")
    if not 56*56 <= args.max_pixels <= 1024*28*28:
        parser.error("max-pixels outside supported benchmark budget")
    rows = load_requests(args.requests)
    # Lazy imports keep unit tests and --help independent of model dependencies.
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; no silent CPU fallback")
    dtype = getattr(torch, args.dtype)
    loaded = time.perf_counter()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, attn_implementation="sdpa", device_map={"": args.device},
        low_cpu_mem_usage=True, local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=56*56,
                                             max_pixels=args.max_pixels, local_files_only=True)
    load_seconds = time.perf_counter()-loaded

    def synchronize():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    def request(row):
        synchronize()
        start = time.perf_counter()
        try:
            messages = convert_messages(row["messages"])
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info(messages)
            inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(args.device)
            synchronize()
            generation_start = time.perf_counter()
            streamer = TokenArrivalRecorder(start, decode=lambda ids: processor.tokenizer.decode(ids, skip_special_tokens=True))
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=args.max_output_tokens, do_sample=False,
                                        use_cache=True, streamer=streamer)
            synchronize()
            end = time.perf_counter()
            metrics = streamer.metrics()
            expected_count = int(output.shape[1]-inputs.input_ids.shape[1])
            if metrics["completion_tokens"] != expected_count:
                raise ValueError("stream callback token count differs from generated sequence")
            answer = processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            eos_ids = getattr(model.generation_config, "eos_token_id", None)
            eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
            last_id = int(output[0, -1]) if expected_count else None
            finish_reason = "eos" if last_id in eos_ids else "length" if expected_count >= args.max_output_tokens else "other"
            return {"id": row["id"], "status": "ok" if answer.strip() else "empty", **metrics,
                    "preprocess_seconds": generation_start-start, "generate_wall_seconds": end-generation_start,
                    "latency_seconds": end-start, "answer": answer,
                    "finish_reason": finish_reason, "truncated": finish_reason == "length"}
        except (ValueError, RuntimeError, OSError) as exc:
            return {"id": row["id"], "status": "failed", "error_type": type(exc).__name__,
                    "latency_seconds": time.perf_counter()-start}
    warmup_results = [request(rows[i % len(rows)]) for i in range(args.warmup)]
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    results = [request(row) for row in rows]
    wall = time.perf_counter()-start
    successful = [row for row in results if row["status"] == "ok"]
    first = [row["first_generated_token_seconds"] for row in successful]
    env = environment()
    env.update(cuda_runtime=torch.version.cuda, device=args.device,
               gpu_name=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
               peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None)
    report = {"recorded_utc": datetime.now(UTC).isoformat(), "backend": "transformers-native-streaming",
        "model": args.model_id, "revision": args.revision, "request_manifest_sha256": request_hash(rows),
        "request_config": {"max_output_tokens": args.max_output_tokens, "temperature": 0, "concurrency": 1},
        "processor_config": {"max_pixels": args.max_pixels, "min_pixels": 56*56},
        "dtype": args.dtype, "attention": "sdpa", "load_seconds_excluded": load_seconds,
        "warmup": args.warmup, "warmup_results": warmup_results, "wall_seconds": wall,
        "requests": len(rows), "successful": len(successful), "results": results, "environment": env,
        "status_counts": {status: sum(row["status"] == status for row in results)
                          for status in sorted({row["status"] for row in results})},
        "successful_definition": "Completed generate call with nonblank decoded text; EOS-only output remains empty even though it emitted a token.",
        "first_generated_token_p50_seconds": statistics.median(first) if first else None,
        "output_tokens_per_second": sum(row["completion_tokens"] for row in successful)/wall,
        "measurement": "Host wall clock from preprocessing start; generated token observed via streamer.put after prompt callback. Not GPU kernel time.",
        "comparison_limit": "API TTFT includes HTTP, server queue and text chunk buffering; native token TTFT differs. Compare first_nonempty_text_seconds cautiously and report both boundaries.",
        "cache_state": "Model loaded once; no cross-request KV cache reused; within-request use_cache=True"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"output": str(args.output), "successful": len(successful), "requests": len(rows)}))
    return 0 if len(successful) == len(rows) and all(r["status"] == "ok" for r in warmup_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
