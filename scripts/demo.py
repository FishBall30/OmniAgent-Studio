"""Actual local tool execution driven by a declared scripted controller, not a VLM."""
import argparse
import hashlib
import io
import json
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw

from agent.backends import ScriptedBackend
from agent.factory import build_registry
from agent.runner import AgentRunner


def fixture_image():
    image = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 20), "Synthetic chart fixture (NOT a model benchmark)", fill="black")
    draw.rectangle((100, 160, 210, 300), fill="#3267c8")
    draw.rectangle((330, 125, 440, 300), fill="#12816a")
    draw.text((120, 140), "2024: 120", fill="black")
    draw.text((350, 105), "2025: 150", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def demo_responses(asset_id):
    return [
        {"action": "tool", "evidence_summary": "Scripted fixture labels are 120 and 150; inspect the chart region.",
         "name": "crop_and_zoom", "arguments": {"asset_id": asset_id, "bbox": [80, 80, 470, 320], "scale": 2}},
        {"action": "tool", "name": "run_python_calc", "arguments": {"expression": "(150-120)/120*100"}},
        {"action": "tool", "name": "memory_save", "arguments": {
            "text": "Synthetic demo fixture: 2024=120, 2025=150, growth=25%", "fact_key": "demo.chart", "asset_ids": [asset_id]}},
        {"action": "tool", "name": "memory_search", "arguments": {"query": "Synthetic demo chart growth", "limit": 1}},
        {"action": "final", "evidence_summary": "Fixture input 120 -> 150; arithmetic tool returned 25.",
         "answer": "Offline scripted demonstration: growth is 25%. The crop, calculation and memory operations actually ran; no model read this image."},
    ]


def run_demo(output: Path, index_backend="faiss"):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="omniagent-demo-") as temporary:
        registry = build_registry(temporary, index_backend=index_backend)
        original = fixture_image()
        asset_id = registry.assets.add_bytes(original, ".png", {"source": "repository synthetic fixture"})
        backend = ScriptedBackend(demo_responses(asset_id))
        runner = AgentRunner(backend, registry)
        result = runner.run("Calculate this fixture's growth and save the asset reference.", [asset_id])
        (output / "synthetic-chart.png").write_bytes(original)
        crop_id = result["trace"][0]["result"]["asset_ids"][0]
        (output / "actual-crop.png").write_bytes(Path(registry.assets.info(crop_id)["path"]).read_bytes())
        result.update({"recorded_utc": datetime.now(UTC).isoformat(),
                       "python": platform.python_version(), "platform": platform.system(),
                       "input_sha256": hashlib.sha256(original).hexdigest(),
                       "visual_feedback_verified": any(
                           isinstance(m.get("content"), list) and any(c.get("type") == "image_url" for c in m["content"])
                           for m in backend.calls[1] if m["role"] == "user")})
        (output / "demo.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/demo"))
    parser.add_argument("--index-backend", choices=["faiss", "numpy"], default="faiss")
    args = parser.parse_args()
    print(json.dumps(run_demo(args.output, args.index_backend), ensure_ascii=False, indent=2))
