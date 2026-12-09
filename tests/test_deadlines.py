"""Deterministic cooperative-deadline tests; advance a clock rather than sleep."""
import json

import pytest

from agent.backends import ScriptedBackend
from agent.factory import build_registry
from agent.runner import AgentRunner
from memory.working_memory import WorkingMemory


@pytest.fixture
def clock(monkeypatch):
    current = [100.0]
    monkeypatch.setattr("agent.runner.time.monotonic", lambda: current[0])
    return current


@pytest.mark.parametrize("elapsed", [1.0, 2.0])
def test_late_backend_final_is_not_accepted(tmp_path, clock, elapsed):
    registry = build_registry(tmp_path, index_backend="numpy")

    class LateBackend:
        mode = "deadline-test-fixture"

        def complete(self, messages, timeout):
            assert timeout == 1
            clock[0] += elapsed
            return json.dumps({"action": "final", "answer": "This late answer must be discarded."})

    result = AgentRunner(LateBackend(), registry, deadline_seconds=1).run("test")
    assert result["status"] == "timeout"
    assert "late answer" not in result["answer"]
    assert result["evidence_summary"] == ""
    assert result["trace"][-1]["phase"] == "after_backend"
    assert result["trace"][-1]["result_discarded"] is True
    assert not any(item.get("action") == "final" for item in result["trace"])


def test_late_tool_result_is_not_fed_back_and_effect_is_not_rolled_back(tmp_path, clock, monkeypatch):
    registry = build_registry(tmp_path, index_backend="numpy")
    execute = registry.execute

    def late_execute(name, arguments):
        result = execute(name, arguments)
        clock[0] += 2
        return result

    monkeypatch.setattr(registry, "execute", late_execute)
    backend = ScriptedBackend([
        {"action": "tool", "name": "memory_save", "arguments": {"text": "The save already happened."}},
        {"action": "final", "answer": "Should not be requested."},
    ])
    result = AgentRunner(backend, registry, deadline_seconds=1).run("test")
    assert result["status"] == "timeout"
    assert len(backend.calls) == 1
    assert result["trace"][-1]["phase"] == "after_tool"
    assert result["trace"][-1]["result_discarded"] is True
    assert result["trace"][-1]["side_effects_may_have_occurred"] is True
    assert not any(item.get("action") == "tool" for item in result["trace"])
    assert registry.memory.search("save already happened")[0]["text"] == "The save already happened."


def test_backend_error_after_deadline_is_timeout(tmp_path, clock):
    registry = build_registry(tmp_path, index_backend="numpy")

    class LateFailure:
        mode = "deadline-test-fixture"

        def complete(self, messages, timeout):
            clock[0] += 2
            raise RuntimeError("late transport failure")

    result = AgentRunner(LateFailure(), registry, deadline_seconds=1).run("test")
    assert result["status"] == "timeout"
    assert result["trace"][-1]["phase"] == "after_backend_error"


def test_archive_crossing_deadline_cannot_return_completed(tmp_path, clock, monkeypatch):
    registry = build_registry(tmp_path, index_backend="numpy")
    save = registry.memory.save

    def late_save(*args, **kwargs):
        result = save(*args, **kwargs)
        clock[0] += 2
        return result

    monkeypatch.setattr(registry.memory, "save", late_save)
    working = WorkingMemory(window_size=1)
    working.add("earlier question", "earlier answer")
    backend = ScriptedBackend([{"action": "final", "answer": "Timely model output, late archival."}])
    result = AgentRunner(backend, registry, deadline_seconds=1, working_memory=working).run("test")
    assert result["status"] == "timeout"
    assert result["trace"][-1]["phase"] == "before_return"
    assert working.turns[-1]["assistant"] == result["answer"]
    assert "Timely model output" not in result["answer"]
