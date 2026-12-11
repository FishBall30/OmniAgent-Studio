import json

import numpy as np
import pytest

from scripts.benchmark_common import TokenArrivalRecorder, load_requests, request_hash
from scripts.benchmark_transformers import convert_messages
from scripts.compare_benchmarks import compare


def test_prompt_is_not_a_generated_token_and_clock_zero_is_valid():
    now = [0.0]
    recorder = TokenArrivalRecorder(0, clock=lambda: now[0], decode=lambda ids: "" if len(ids) == 1 else "hello")
    recorder.put(np.array([[10, 11, 12]]))
    assert recorder.metrics()["first_generated_token_seconds"] is None
    now[0] = 0.5
    recorder.put(np.array([13]))
    now[0] = 0.8
    recorder.put(np.array([14]))
    now[0] = 1.0
    recorder.end()
    assert recorder.metrics() == {"input_tokens": 3, "completion_tokens": 2,
                                  "first_generated_token_seconds": 0.5, "first_nonempty_text_seconds": 0.8}
    with pytest.raises(ValueError):
        recorder.put(np.array([15]))


def test_empty_generation_has_no_fake_ttft():
    recorder = TokenArrivalRecorder(10, clock=lambda: 11)
    recorder.put(np.array([[1, 2]]))
    recorder.end()
    assert recorder.metrics()["completion_tokens"] == 0
    assert recorder.metrics()["first_generated_token_seconds"] is None


def test_shared_request_identity_and_duplicate_rejection(tmp_path):
    path = tmp_path / "requests.jsonl"
    row = {"id": "one", "messages": [{"role": "user", "content": "hello"}]}
    path.write_text(json.dumps(row)+"\n", encoding="utf-8")
    assert request_hash(load_requests(path)) == request_hash([row])
    assert request_hash([row]) != request_hash([{**row, "id": "two"}])
    path.write_text((json.dumps(row)+"\n")*2, encoding="utf-8")
    with pytest.raises(ValueError):
        load_requests(path)


def test_native_adapter_does_not_fetch_remote_assets():
    with pytest.raises(ValueError, match="data URLs only"):
        convert_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}]}])


def test_comparison_rejects_mismatches_and_preserves_distinct_clocks():
    common = {"request_manifest_sha256": "same", "request_config": {"max_output_tokens": 32},
              "revision": "fixed", "successful": 1, "output_tokens_per_second": 4}
    native = {**common, "backend": "transformers-native-streaming", "results": [{"id": "q1", "status": "ok",
              "first_generated_token_seconds": 0.5, "first_nonempty_text_seconds": 0.8, "latency_seconds": 1}]}
    api = {**common, "backend": "openai-compatible-streaming-api", "results": [{"id": "q1", "status": "ok", "ttft_seconds": 0.9, "latency_seconds": 1.2}]}
    report = compare(native, api)
    assert report["native"]["first_generated_token_p50_seconds"] == 0.5
    assert report["api"]["first_nonempty_http_content_p50_seconds"] == 0.9
    with pytest.raises(ValueError, match="request_manifest_sha256"):
        compare(native, {**api, "request_manifest_sha256": "different"})
