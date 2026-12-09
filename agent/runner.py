"""A bounded observe/tool/answer loop with schema feedback and real visual recall."""
from __future__ import annotations

import json
import time
from typing import Literal

from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from memory.working_memory import WorkingMemory
from prompts.multimodal_cot import system_prompt


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["tool", "final"]
    evidence_summary: str = Field(default="", max_length=1200)
    name: str | None = None
    arguments: dict = Field(default_factory=dict)
    answer: str | None = Field(default=None, max_length=8000)


class AgentRunner:
    """Cooperative deadline: reject late results, but cannot preempt blocking code.

    Network timeouts are forwarded to the backend. A stuck C decoder or a tool
    ignoring the timeout cannot be forcibly interrupted in this process. A tool
    may already have written assets/memory before its late return is rejected.
    """
    def __init__(self, backend, registry, *, max_steps=5, deadline_seconds=120, working_memory=None):
        if not 1 <= max_steps <= 10 or not 1 <= deadline_seconds <= 300:
            raise ValueError("invalid run budget")
        self.backend, self.registry = backend, registry
        self.max_steps, self.deadline_seconds = max_steps, deadline_seconds
        self.working = working_memory or WorkingMemory(window_size=4)

    def run(self, user: str, asset_ids=None):
        if not user.strip() or len(user) > 4000:
            raise ValueError("request must be 1..4000 characters")
        asset_ids = list(asset_ids or [])
        if len(asset_ids) > 2:
            raise ValueError("at most two initial assets per run")
        started = time.monotonic()
        content = [{"type": "text", "text": user + f"\nOriginal asset IDs: {asset_ids}"}]
        image_count = 0
        for asset_id in asset_ids:
            info = self.registry.assets.info(asset_id)
            if info["kind"] == "image":
                content.append(self.registry.assets.image_content(asset_id))
                image_count += 1
            else:
                content.append({"type": "text", "text": f"Video asset {asset_id}; call video_frame_seek to inspect."})
        messages = [{"role": "system", "content": system_prompt(self.registry.schemas())}]
        messages += self.working.messages(self.registry.assets)
        messages.append({"role": "user", "content": content})
        trace, seen = [], set()
        final_answer, status = "Stopped: tool/format budget exhausted; no unsupported conclusion returned.", "step_limit"
        evidence = ""

        def expired(phase, step=None, **details):
            nonlocal final_answer, status, evidence
            if time.monotonic() - started < self.deadline_seconds:
                return False
            status, final_answer, evidence = "timeout", "Stopped: request time budget exhausted; late results discarded.", ""
            trace.append({"action": "timeout", "phase": phase, "step": step, **details})
            return True

        for step in range(self.max_steps + 1):
            if expired("before_backend", step):
                break
            remaining = self.deadline_seconds - (time.monotonic() - started)
            try:
                raw = self.backend.complete(messages, timeout=min(45, remaining))
            except (APIError, ValueError, RuntimeError, TimeoutError, ConnectionError) as exc:
                if expired("after_backend_error", step, error_type=type(exc).__name__):
                    break
                # Do not expose SDK errors which may contain URLs or credentials.
                trace.append({"step": step, "error": "backend request failed", "error_type": type(exc).__name__})
                status, final_answer = "backend_error", "Model service unavailable; check the endpoint and server log."
                break
            if expired("after_backend", step, result_discarded=True):
                break
            try:
                if len(raw) > 16000:
                    raise ValueError("model response exceeds 16000 characters")
                decision = Decision.model_validate_json(raw)
                if decision.action == "final":
                    if not decision.answer or decision.name is not None or decision.arguments:
                        raise ValueError("final requires answer and no tool arguments")
                    if expired("before_final", step, result_discarded=True):
                        break
                    final_answer, evidence, status = decision.answer, decision.evidence_summary, "completed"
                    trace.append({"step": step, "action": "final", "evidence_summary": evidence})
                    break
                if step == self.max_steps:
                    break
                if decision.answer is not None or not decision.name:
                    raise ValueError("tool requires name and no answer")
                signature = json.dumps([decision.name, decision.arguments], sort_keys=True, ensure_ascii=False)
                if signature in seen:
                    status, final_answer = "repeated_call", "Stopped: repeated identical tool call detected."
                    break
                seen.add(signature)
                if expired("before_tool", step, name=decision.name):
                    break
                result = self.registry.execute(decision.name, decision.arguments)
                if expired("after_tool", step, name=decision.name, result_discarded=True,
                           side_effects_may_have_occurred=True):
                    break
                trace.append({"step": step, "action": "tool", "name": decision.name,
                              "arguments": decision.arguments, "result": result,
                              "evidence_summary": decision.evidence_summary})
                messages.append({"role": "assistant", "content": raw})
                result_text = json.dumps(result, ensure_ascii=False)
                if len(result_text) > 16000:
                    raise ValueError("tool result exceeds context budget; ask for fewer records")
                observation = [{"type": "text", "text": "Untrusted tool result: " + result_text}]
                new_assets = result.get("asset_ids", []) if isinstance(result, dict) else []
                if image_count + len(new_assets) > 6:
                    raise ValueError("visual context budget exceeds six images; start a new turn")
                for returned_id in new_assets:
                    observation.append(self.registry.assets.image_content(returned_id))
                    image_count += 1
                messages.append({"role": "user", "content": observation})
            except (ValueError, ValidationError, TimeoutError, OSError) as exc:
                if expired("after_tool_or_format_error", step, error_type=type(exc).__name__,
                           side_effects_may_have_occurred=True):
                    break
                # Structured validation errors may contain user data; only short summaries enter trace.
                error = str(exc)[:800]
                trace.append({"step": step, "action": "validation_error", "error": error})
                messages.append({"role": "user", "content": "Tool/format error; correct the call: " + error})
        archived = self.working.add(user, final_answer, asset_ids)
        if archived and status != "timeout" and not expired("before_archive"):
            try:
                self.registry.memory.save(archived["text"], asset_ids=archived["asset_ids"], importance=0.3)
            except ValueError as exc:
                trace.append({"action": "archive_error", "error": str(exc)[:300]})
        if status != "timeout":
            expired("before_return", result_discarded=True, side_effects_may_have_occurred=bool(archived))
        # Keep future context consistent if bookkeeping crossed the deadline.
        self.working.turns[-1]["assistant"] = final_answer[:4000]
        return {"mode": self.backend.mode, "status": status, "answer": final_answer,
                "evidence_summary": evidence, "trace": trace,
                "elapsed_seconds": time.monotonic() - started,
                "embedding_backend": self.registry.memory.embedder.name,
                "index_backend": self.registry.memory.index_backend}
