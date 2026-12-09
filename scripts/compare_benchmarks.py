"""Compare matched manifests without equating HTTP text latency with GPU time."""
import argparse
import json
import statistics
from pathlib import Path


def compare(native, api):
    for key in ["request_manifest_sha256", "request_config", "revision"]:
        if not native.get(key) or native[key] != api.get(key) or native[key] == "not-recorded":
            raise ValueError(f"comparison requires matching recorded {key}")
    if native.get("backend") != "transformers-native-streaming" or api.get("backend") != "openai-compatible-streaming-api":
        raise ValueError("expected native and API streaming reports")
    def median(report, key):
        values = [r[key] for r in report["results"] if r["status"] == "ok" and r.get(key) is not None]
        return statistics.median(values) if values else None
    return {"request_manifest_sha256": native["request_manifest_sha256"], "revision": native["revision"],
            "request_config": native["request_config"],
            "native": {"first_generated_token_p50_seconds": median(native, "first_generated_token_seconds"),
                       "first_nonempty_text_p50_seconds": median(native, "first_nonempty_text_seconds"),
                       "request_wall_p50_seconds": median(native, "latency_seconds"),
                       "successful": native["successful"], "output_tokens_per_second": native["output_tokens_per_second"]},
            "api": {"first_nonempty_http_content_p50_seconds": median(api, "ttft_seconds"),
                    "request_wall_p50_seconds": median(api, "latency_seconds"),
                    "successful": api["successful"], "output_tokens_per_second": api["output_tokens_per_second"]},
            "interpretation": "These are different end-to-end host measurement boundaries, not isolated GPU kernel speed. No TTFT speedup ratio is computed.",
            "remaining_controls": "Verify actual server model revision, GPU, dtype, processor limits, output quality/token lengths, cache state and warmup. A matching declared revision alone is not proof."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("api", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.native.read_text(encoding="utf-8")), json.loads(args.api.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
