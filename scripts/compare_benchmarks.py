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
    def index_results(report):
        rows = report["results"]
        if not rows or any(not isinstance(row.get("id"), str) or not row["id"] for row in rows):
            raise ValueError("comparison requires nonempty result IDs")
        indexed = {row["id"]: row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError("duplicate result ID")
        if report.get("requests", len(rows)) != len(rows):
            raise ValueError("result coverage differs from request count")
        if report["successful"] != sum(row["status"] == "ok" for row in rows):
            raise ValueError("successful count differs from result statuses")
        return indexed

    native_rows, api_rows = index_results(native), index_results(api)
    if set(native_rows) != set(api_rows):
        raise ValueError("comparison requires identical complete result ID coverage")
    native_ok = {key for key, row in native_rows.items() if row["status"] == "ok"}
    api_ok = {key for key, row in api_rows.items() if row["status"] == "ok"}
    common = native_ok & api_ok
    def median(report, key):
        values = [r[key] for r in report["results"] if r["id"] in common and r.get(key) is not None]
        return statistics.median(values) if values else None
    return {"request_manifest_sha256": native["request_manifest_sha256"], "revision": native["revision"],
            "request_config": native["request_config"],
            "comparison_status": "paired_successes" if common else "no_common_success",
            "pairing": {"total_requests": len(native_rows), "common_success_ids": sorted(common),
                        "paired_count": len(common), "native_only_success_ids": sorted(native_ok-api_ok),
                        "api_only_success_ids": sorted(api_ok-native_ok),
                        "native_unsuccessful_ids": sorted(set(native_rows)-native_ok),
                        "api_unsuccessful_ids": sorted(set(api_rows)-api_ok)},
            "native": {"first_generated_token_p50_seconds": median(native, "first_generated_token_seconds"),
                       "first_nonempty_text_p50_seconds": median(native, "first_nonempty_text_seconds"),
                       "request_wall_p50_seconds": median(native, "latency_seconds"),
                       "successful": native["successful"], "output_tokens_per_second": native["output_tokens_per_second"]},
            "api": {"first_nonempty_http_content_p50_seconds": median(api, "ttft_seconds"),
                    "request_wall_p50_seconds": median(api, "latency_seconds"),
                    "successful": api["successful"], "output_tokens_per_second": api["output_tokens_per_second"]},
            "statistics_scope": "Latency medians use only identical IDs successful in both runs. Successful counts and output_tokens_per_second describe each full run, including its failed-request wall time, not the paired subset.",
            "interpretation": "These are different host measurement boundaries, not isolated GPU kernel speed. No TTFT speedup ratio is computed. With no common successes, paired latency is unavailable; success-only statistics do not erase failures.",
            "remaining_controls": "Verify actual server model revision, GPU, dtype, processor limits, output quality/token lengths, cache state and warmup. A matching declared revision alone is not proof."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("api", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output must be a new file; preserve previous evidence")
    result = compare(json.loads(args.native.read_text(encoding="utf-8")), json.loads(args.api.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
