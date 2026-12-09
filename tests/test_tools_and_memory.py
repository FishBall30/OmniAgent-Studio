import io
import json

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from agent.backends import ScriptedBackend
from agent.factory import build_registry
from agent.runner import AgentRunner
from memory.asset_store import AssetStore
from memory.embeddings import HashEmbedder
from memory.episodic_memory import EpisodicMemory
from memory.working_memory import WorkingMemory
from scripts.demo import run_demo
from tools.calc_tools import run_python_calc
from tools.vision_tools import crop_and_zoom, video_frame_seek


def png(size=(100, 80)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (255, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def registry(tmp_path):
    return build_registry(tmp_path, index_backend="numpy")


@pytest.mark.parametrize("expression,value", [("(150-120)/120*100", 25), ("-2**3+10", 2), ("7//2", 3), ("2**10", 1024)])
def test_calculator_values(expression, value):
    assert run_python_calc(expression)["value"] == value


@pytest.mark.parametrize("expression", ["__import__('os').system('echo bad')", "(1).__class__", "[1]*1000000", "True+2", "2**1000000", "1/0", "1e309", "(-1)**0.5", "abs(-1)"])
def test_calculator_rejects_unsafe_or_unbounded(expression):
    with pytest.raises(ValueError):
        run_python_calc(expression)


def test_assets_persist_and_reject_paths(tmp_path):
    store = AssetStore(tmp_path / "assets")
    asset_id = store.add_bytes(png(), ".png")
    assert store.add_bytes(png(), ".png") == asset_id
    assert AssetStore(tmp_path / "assets").info(asset_id)["kind"] == "image"
    for invalid in ["../secret", "a"*64]:
        with pytest.raises(ValueError):
            store.info(invalid)
    with pytest.raises(UnidentifiedImageError):
        store.add_bytes(b"not an image", ".png")


def test_crop_geometry_and_original_retention(registry):
    original = registry.assets.add_bytes(png(), ".png")
    result = crop_and_zoom(registry.assets, original, [10, 20, 40, 50], 2)
    with Image.open(registry.assets.info(result["asset_ids"][0])["path"]) as image:
        assert image.size == (60, 60)
        assert image.getpixel((10, 10)) == (255, 20, 30)
    assert registry.assets.info(original)["kind"] == "image"
    for bbox in [[-1, 0, 10, 10], [10, 20, 10, 40], [0, 0, 101, 80]]:
        with pytest.raises(ValueError):
            crop_and_zoom(registry.assets, original, bbox)


def test_video_frame_times_and_limits(tmp_path, registry):
    import cv2
    path = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    writer.release()
    asset_id = registry.assets.add_file(path)
    result = video_frame_seek(registry.assets, asset_id, 0, 2, 4)
    assert len(result["asset_ids"]) == 4
    assert result["timestamps_sec"] == [0.2, 0.7, 1.2, 1.7]
    with pytest.raises(ValueError):
        video_frame_seek(registry.assets, asset_id, 0, 3, 4)
    with pytest.raises(ValueError):
        video_frame_seek(registry.assets, asset_id, 0, 2, 99)


def test_memory_explicit_revision_not_similarity(registry):
    memory = registry.memory
    first = memory.save("I prefer tea", fact_key="user.drink")
    second = memory.save("I prefer tea", fact_key="other.drink")
    assert first["id"] != second["id"]
    assert len(memory.search("tea")) == 2
    with pytest.raises(ValueError):
        memory.save("I prefer coffee", fact_key="other.drink", replace_id=first["id"])
    replacement = memory.save("I prefer coffee", fact_key="user.drink", replace_id=first["id"])
    assert replacement["supersedes"] == first["id"]
    results = memory.search("coffee")
    assert first["id"] not in {r["id"] for r in results}
    reloaded = EpisodicMemory(memory.path, HashEmbedder(), index_backend="numpy", assets=registry.assets)
    assert reloaded.search("coffee")[0]["text"] == "I prefer coffee"


def test_faiss_and_numpy_rank_same(tmp_path):
    pytest.importorskip("faiss")
    path = tmp_path / "memory.db"
    memory = EpisodicMemory(path, HashEmbedder(), index_backend="faiss")
    memory.save("chart revenue report", importance=0.8)
    memory.save("video cat jumping", importance=0.2)
    other = EpisodicMemory(path, HashEmbedder(), index_backend="numpy")
    now = 1e10
    assert [r["id"] for r in memory.search("chart", now=now)] == [r["id"] for r in other.search("chart", now=now)]


def test_working_memory_bounds_and_asset_reference():
    memory = WorkingMemory(window_size=4, summary_limit=1000)
    archived = None
    for i in range(12):
        archived = memory.add(f"question {i}", "answer"*30, ["a"*64])
    assert len(memory.turns) == 4
    assert archived["asset_ids"] == ["a"*64]
    assert sum(len(x["text"]) + 65*len(x["asset_ids"]) for x in memory.summaries) <= 1000


def test_registry_strict_types_and_extra_fields(registry):
    with pytest.raises(ValueError):
        registry.execute("run_python_calc", {"expression": "2+2", "shell": "bad"})
    with pytest.raises(ValueError):
        registry.execute("memory_search", {"query": "hello", "limit": "5"})
    with pytest.raises(ValueError):
        registry.execute("unknown", {})


def test_runner_repairs_schema_errors_and_circuits_repeat(registry):
    call = {"action": "tool", "name": "run_python_calc", "arguments": {"expression": "2+2"}}
    backend = ScriptedBackend(["not JSON", call, call])
    result = AgentRunner(backend, registry).run("calculate")
    assert result["status"] == "repeated_call"
    assert result["trace"][0]["action"] == "validation_error"
    assert result["trace"][1]["result"]["value"] == 4


def test_tool_crop_is_actually_sent_to_backend(registry):
    asset_id = registry.assets.add_bytes(png(), ".png")
    backend = ScriptedBackend([
        {"action": "tool", "name": "crop_and_zoom", "arguments": {"asset_id": asset_id, "bbox": [0, 0, 20, 20]}},
        {"action": "final", "answer": "Observed crop."},
    ])
    result = AgentRunner(backend, registry).run("inspect", [asset_id])
    assert result["status"] == "completed"
    final_observation = backend.calls[1][-1]["content"]
    assert final_observation[1]["type"] == "image_url"
    assert final_observation[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_scripted_demo_records_real_tools(tmp_path):
    result = run_demo(tmp_path, "numpy")
    assert result["status"] == "completed"
    assert result["trace"][1]["result"]["value"] == 25
    assert result["trace"][3]["result"][0]["asset_ids"]
    assert json.loads((tmp_path / "demo.json").read_text(encoding="utf-8"))["mode"].startswith("offline-scripted")
