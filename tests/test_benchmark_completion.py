"""Protocol and paired-statistic regressions; no model or hosted API executed."""
import contextlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import benchmark, benchmark_transformers
from scripts.compare_benchmarks import compare


@pytest.mark.parametrize(('answer', 'finish', 'status'), [
    ('partial answer', None, 'incomplete'),
    ('   ', 'stop', 'empty'),
    ('answer', 'stop', 'ok'),
    ('bounded answer', 'length', 'ok'),
    ('partial answer', 'content_filter', 'unsupported_finish'),
])
def test_api_requires_terminal_event_and_nonblank_text(tmp_path, monkeypatch, answer, finish, status):
    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __iter__(self):
            yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
                delta=SimpleNamespace(content=answer), finish_reason=None)])
            if finish is not None:
                yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
                    delta=SimpleNamespace(content=None), finish_reason=finish)])
                yield SimpleNamespace(usage=SimpleNamespace(completion_tokens=2, prompt_tokens=4), choices=[])

    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: Stream()))

    requests = tmp_path / 'requests.jsonl'
    requests.write_text(json.dumps({'id': 'q1', 'messages': [{'role': 'user', 'content': 'hello'}]})+'\n')
    output = tmp_path / 'report.json'
    monkeypatch.setattr(benchmark, 'OpenAI', Client)
    monkeypatch.setattr(sys, 'argv', ['benchmark', str(requests), '--output', str(output), '--warmup', '0'])
    code = benchmark.main()
    report = json.loads(output.read_text())
    row = report['results'][0]
    assert row['status'] == status
    assert row['answer'] == answer
    assert row['finish_reason'] == finish
    assert row['truncated'] is (finish == 'length')
    assert row['latency_seconds'] >= 0
    assert report['requests'] == 1 and report['successful'] == (status == 'ok')
    assert code == (0 if status == 'ok' else 1)
    assert report['status_counts'] == {status: 1}


@pytest.mark.parametrize('answer', ['', 'visible answer'])
def test_native_eos_token_is_not_a_nonempty_answer(tmp_path, monkeypatch, answer):
    class Inputs(dict):
        def to(self, device):
            return self

        @property
        def input_ids(self):
            return self['input_ids']

    class Model:
        generation_config = SimpleNamespace(eos_token_id=2)

        def eval(self):
            return self

        def generate(self, **kwargs):
            streamer = kwargs['streamer']
            streamer.put(kwargs['input_ids'])
            ids = [13, 2] if answer else [2]
            for token in ids:
                streamer.put(np.array([token]))
            streamer.end()
            return np.array([[11, 12] + ids])

    class Processor:
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: answer if 13 in ids else '')

        def apply_chat_template(self, *args, **kwargs):
            return 'prompt'

        def __call__(self, **kwargs):
            return Inputs(input_ids=np.array([[11, 12]]))

        def batch_decode(self, *args, **kwargs):
            return [answer]

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        float32='float32', inference_mode=contextlib.nullcontext, version=SimpleNamespace(cuda=None)))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: Processor()),
        Qwen2_5_VLForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **kw: Model())))
    monkeypatch.setitem(sys.modules, 'qwen_vl_utils', SimpleNamespace(process_vision_info=lambda messages: (None, None)))
    requests = tmp_path / 'requests.jsonl'
    requests.write_text(json.dumps({'id': 'q1', 'messages': [{'role': 'user', 'content': 'hello'}]})+'\n')
    output = tmp_path / 'report.json'
    monkeypatch.setattr(sys, 'argv', ['native', str(requests), '--model-path', str(tmp_path), '--model-id', 'fixture',
        '--revision', 'fixed', '--output', str(output), '--device', 'cpu', '--dtype', 'float32', '--warmup', '0'])
    code = benchmark_transformers.main()
    report = json.loads(output.read_text())
    row = report['results'][0]
    assert row['completion_tokens'] == (2 if answer else 1)
    assert row['status'] == ('ok' if answer else 'empty')
    assert row['finish_reason'] == 'eos'
    assert row['truncated'] is False
    assert row['first_generated_token_seconds'] is not None
    assert (row['first_nonempty_text_seconds'] is None) is (not answer)
    assert code == (0 if answer else 1)


def reports():
    common = {'request_manifest_sha256': 'same', 'request_config': {'max_output_tokens': 32},
              'revision': 'fixed', 'successful': 1, 'output_tokens_per_second': 4, 'requests': 2}
    native = {**common, 'backend': 'transformers-native-streaming', 'results': [
        {'id': 'q1', 'status': 'ok', 'first_generated_token_seconds': 0.1,
         'first_nonempty_text_seconds': 0.1, 'latency_seconds': 0.2}, {'id': 'q2', 'status': 'failed'}]}
    api = {**common, 'backend': 'openai-compatible-streaming-api', 'results': [
        {'id': 'q1', 'status': 'failed'}, {'id': 'q2', 'status': 'ok', 'ttft_seconds': 10, 'latency_seconds': 11}]}
    return native, api


def test_disjoint_successes_have_no_paired_latency():
    native, api = reports()
    result = compare(native, api)
    assert result['comparison_status'] == 'no_common_success'
    assert result['pairing']['paired_count'] == 0
    assert result['pairing']['native_only_success_ids'] == ['q1']
    assert result['pairing']['api_only_success_ids'] == ['q2']
    assert result['native']['request_wall_p50_seconds'] is None
    assert result['api']['first_nonempty_http_content_p50_seconds'] is None


def test_latency_uses_only_common_success_ids_and_preserves_failures():
    native, api = reports()
    for report in (native, api):
        report['requests'], report['successful'] = 3, 2
    native['results'].append({'id': 'q3', 'status': 'ok', 'first_generated_token_seconds': 0.4,
                             'first_nonempty_text_seconds': 0.4, 'latency_seconds': 0.6})
    api['results'].append({'id': 'q3', 'status': 'ok', 'ttft_seconds': 0.5, 'latency_seconds': 0.7})
    result = compare(native, api)
    assert result['pairing']['total_requests'] == 3
    assert result['pairing']['common_success_ids'] == ['q3']
    assert result['native']['request_wall_p50_seconds'] == 0.6
    assert result['api']['request_wall_p50_seconds'] == 0.7
    assert result['native']['successful'] == result['api']['successful'] == 2
    assert result['pairing']['native_unsuccessful_ids'] == ['q2']


def test_comparison_refuses_missing_and_duplicate_result_ids():
    native, api = reports()
    api['results'][0]['id'] = 'unrelated'
    with pytest.raises(ValueError, match='coverage'):
        compare(native, api)
    api['results'][0]['id'] = 'q2'
    with pytest.raises(ValueError, match='duplicate'):
        compare(native, api)
