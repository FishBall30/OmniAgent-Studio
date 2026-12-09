"""Stream actual API requests and measure first nonempty content token, not headers."""
import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from openai import APIError, OpenAI


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("requests", type=Path, help="JSONL: {id, messages}; assets use data URLs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 16 or not 0 <= args.warmup <= 10:
        parser.error("concurrency 1..16 and warmup 0..10 required")
    rows = [json.loads(line) for line in args.requests.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len(rows) > 1000 or len({r["id"] for r in rows}) != len(rows):
        parser.error("1..1000 requests with unique IDs required")
    client = OpenAI(base_url=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                    api_key=os.getenv("VLLM_API_KEY", "local"), timeout=120, max_retries=0)
    model = os.getenv("VLLM_MODEL", "omnitune-vlm")

    def request(row):
        start, first, usage = time.perf_counter(), None, None
        try:
            stream = client.chat.completions.create(model=model, messages=row["messages"],
                temperature=0, max_tokens=256, stream=True, stream_options={"include_usage": True})
            with stream:
                for chunk in stream:
                    if chunk.usage:
                        usage = chunk.usage.completion_tokens
                    if first is None and chunk.choices and chunk.choices[0].delta.content:
                        first = time.perf_counter()
            return {"id": row["id"], "status": "ok" if first else "empty",
                    "ttft_seconds": first - start if first else None,
                    "latency_seconds": time.perf_counter() - start, "completion_tokens": usage}
        except (APIError, ValueError, OSError) as exc:
            return {"id": row["id"], "status": "failed", "error_type": type(exc).__name__}
    for i in range(args.warmup):
        request(rows[i % len(rows)])
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(request, rows))
    wall = time.perf_counter() - start
    good = [r for r in results if r["status"] == "ok"]
    ttft = sorted(r["ttft_seconds"] for r in good)
    tokens_known = bool(good) and all(r["completion_tokens"] is not None for r in good)
    report = {"recorded_utc": datetime.now(UTC).isoformat(), "model": model,
        "requests": len(rows), "successful": len(good), "concurrency": args.concurrency,
        "warmup": args.warmup, "wall_seconds": wall,
        "ttft_p50_seconds": statistics.median(ttft) if ttft else None,
        "ttft_p95_seconds": ttft[min(len(ttft)-1, int(0.95*len(ttft)))] if ttft else None,
        "output_tokens_per_second": sum(r["completion_tokens"] for r in good)/wall if tokens_known else None,
        "results": results, "cache_state": "uncontrolled; document and rerun cold/warm separately"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    return 0 if len(good) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
