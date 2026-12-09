"""Send an actual chart to an explicitly configured local model endpoint."""
import argparse
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from agent.backends import OpenAIBackend
from agent.factory import build_registry
from agent.runner import AgentRunner
from scripts.demo import fixture_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/live-smoke.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="omniagent-live-") as temporary:
        registry = build_registry(temporary)
        asset_id = registry.assets.add_bytes(fixture_image(), ".png")
        backend = OpenAIBackend(os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                                os.getenv("VLLM_MODEL", "omnitune-vlm"), os.getenv("VLLM_API_KEY", "local"))
        result = AgentRunner(backend, registry).run(
            "Read the chart values, use a crop if needed, and calculate percentage growth with the calculator.", [asset_id])
        result["recorded_utc"] = datetime.now(UTC).isoformat()
        result["factual_pass_requires_human_review"] = "Verify values 120 and 150, result 25%, correct source citation."
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": result["status"], "output": str(args.output)}))
        return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
