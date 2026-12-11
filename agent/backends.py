"""OpenAI-compatible JSON chat adapter and an explicitly scripted offline fixture."""
from __future__ import annotations

import json


class OpenAIBackend:
    mode = "live-openai-compatible"

    def __init__(self, base_url="http://127.0.0.1:8000/v1", model="omnitune-vlm", api_key="local", timeout=45, http_client=None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0,
                             http_client=http_client)
        self.model = model

    def complete(self, messages, timeout=45):
        response = self.client.with_options(timeout=timeout).chat.completions.create(
            model=self.model, messages=messages, temperature=0,
            max_tokens=512, response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("model returned no JSON content")
        return content


class ScriptedBackend:
    mode = "offline-scripted-NOT-model-inference"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, timeout=45):
        self.calls.append(messages.copy())
        if not self.responses:
            raise ValueError("scripted responses exhausted")
        reply = self.responses.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
