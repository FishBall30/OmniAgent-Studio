"""Stream API requests and measure first nonempty content chunk, not headers."""
import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from openai import APIError, OpenAI

from scripts.benchmark_common import environment, load_requests, request_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("requests", type=Path, help="JSONL: {id, messages}; assets use data URLs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--revision", default="not-recorded", help="actual served model commit; verify on server")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output must be a new file; preserve previous evidence")
    if not 1 <= args.concurrency <= 16 or not 0 <= args.warmup <= 10 or not 1 <= args.max_output_tokens <= 2048:
        parser.error("concurrency1..16, warmup0..10 and output tokens1..2048 required")
    rows = load_requests(args.requests)
    client = OpenAI(base_url=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                    api_key=os.getenv("VLLM_API_KEY", "local"), timeout=120, max_retries=0)
    model = os.getenv("VLLM_MODEL", "omnitune-vlm")

    def request(row):
        start, first, usage, prompt_tokens = time.perf_counter(), None, None, None
        parts, finish_reason = [], None
        try:
            stream = client.chat.completions.create(model=model, messages=row["messages"],
                temperature=0, max_tokens=args.max_output_tokens, stream=True, stream_options={"include_usage": True})
            with stream:
                for chunk in stream:
                    if chunk.usage:
                        usage = chunk.usage.completion_tokens
                        prompt_tokens = chunk.usage.prompt_tokens
                    if chunk.choices:
                        choice = chunk.choices[0]
                        if choice.delta.content:
                            parts.append(choice.delta.content)
                            if first is None:
                                first = time.perf_counter()
                        if choice.finish_reason is not None:
                            finish_reason = choice.finish_reason
            answer = "".join(parts)
            if finish_reason is None:
                status = "incomplete"
            elif finish_reason not in {"stop", "length"}:
                status = "unsupported_finish"
            else:
                status = "ok" if answer.strip() else "empty"
            return {"id": row["id"], "status": status, "answer": answer,
                    "finish_reason": finish_reason, "truncated": finish_reason == "length",
                    "ttft_seconds": first - start if first is not None else None,
                    "latency_seconds": time.perf_counter() - start, "completion_tokens": usage,
                    "input_tokens": prompt_tokens}
        except (APIError, ValueError, OSError) as exc:
            return {"id": row["id"], "status": "failed", "error_type": type(exc).__name__,
                    "answer": "".join(parts), "finish_reason": finish_reason,
                    "ttft_seconds": first - start if first is not None else None,
                    "latency_seconds": time.perf_counter() - start,
                    "completion_tokens": usage, "input_tokens": prompt_tokens}
    warmup_results = [request(rows[i % len(rows)]) for i in range(args.warmup)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(request, rows))
    wall = time.perf_counter() - start
    good = [r for r in results if r["status"] == "ok"]
    ttft = sorted(r["ttft_seconds"] for r in good)
    tokens_known = bool(good) and all(r["completion_tokens"] is not None for r in good)
    report = {"recorded_utc": datetime.now(UTC).isoformat(), "model": model,
        "backend": "openai-compatible-streaming-api", "revision": args.revision,
        "request_manifest_sha256": request_hash(rows), "environment": environment(),
        "request_config": {"max_output_tokens": args.max_output_tokens, "temperature": 0, "concurrency": args.concurrency},
        "measurement": "Client wall clock from HTTP request start to first nonempty content chunk; includes network, server queue and buffering. Not GPU kernel time.",
        "server_environment": "Record separately: server packages, GPU/driver, precision, processor limits, cache settings and model revision",
        "requests": len(rows), "successful": len(good), "concurrency": args.concurrency,
        "status_counts": {status: sum(row["status"] == status for row in results)
                          for status in sorted({row["status"] for row in results})},
        "successful_definition": "Nonblank text plus terminal finish_reason stop or length; length is reported as truncated.",
        "warmup": args.warmup, "warmup_results": warmup_results, "wall_seconds": wall,
        "ttft_p50_seconds": statistics.median(ttft) if ttft else None,
        "ttft_p95_seconds": ttft[min(len(ttft)-1, int(0.95*len(ttft)))] if ttft else None,
        "output_tokens_per_second": sum(r["completion_tokens"] for r in good)/wall if tokens_known else None,
        "results": results, "cache_state": "uncontrolled; document and rerun cold/warm separately"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    return 0 if len(good) == len(rows) and all(r["status"] == "ok" for r in warmup_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
