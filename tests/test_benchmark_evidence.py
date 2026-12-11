"""A rerun must neither erase previous evidence nor start a model/API call."""
import sys

import pytest

from scripts import benchmark, benchmark_transformers, compare_benchmarks


@pytest.mark.parametrize('kind', ['api', 'native', 'comparison'])
def test_existing_output_fails_before_backend_or_comparison(tmp_path, monkeypatch, kind):
    output = tmp_path / 'existing-report.json'
    sentinel = b'previous raw experiment; keep every byte\r\n'
    output.write_bytes(sentinel)
    inputs = tmp_path / 'input.jsonl'
    inputs.write_text('not parsed because output already exists')
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('backend/input processing must not begin')

    if kind == 'api':
        module = benchmark
        monkeypatch.setattr(module, 'load_requests', forbidden)
        monkeypatch.setattr(module, 'OpenAI', forbidden)
        arguments = [str(inputs), '--output', str(output)]
    elif kind == 'native':
        module = benchmark_transformers
        monkeypatch.setattr(module, 'load_requests', forbidden)
        arguments = [str(inputs), '--output', str(output), '--model-path', str(tmp_path),
                     '--model-id', 'fixture', '--revision', 'fixed']
    else:
        module = compare_benchmarks
        monkeypatch.setattr(module, 'compare', forbidden)
        # The output aliases the native input: the original destructive case.
        arguments = [str(output), str(inputs), '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', ['benchmark', *arguments])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert calls == []
    assert output.read_bytes() == sentinel
