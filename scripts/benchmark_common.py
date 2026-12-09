"""Shared request identity and timing helpers; imports no model or CUDA library."""
import hashlib
import json
import platform
import time
from importlib.metadata import PackageNotFoundError, version


def load_requests(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len(rows) > 1000 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("1..1000 requests with unique IDs required")
    if any(not isinstance(row.get("messages"), list) or not row["messages"] for row in rows):
        raise ValueError("each request needs nonempty messages")
    return rows


def request_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def environment():
    packages = {}
    for name in ["torch", "torchvision", "transformers", "accelerate", "qwen-vl-utils", "openai"]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "os": platform.system(), "packages": packages}


class TokenArrivalRecorder:
    """Duck-typed Transformers streamer (put/end), batch size one only.

    The first callback contains the prompt and is excluded. Generated IDs arrive
    on the host in generate's streaming path; these are host-observed latencies,
    not CUDA-event kernel time. Optional decoded-text timing exposes buffering.
    """
    def __init__(self, started, *, clock=time.perf_counter, decode=None):
        self.started, self.clock, self.decode = started, clock, decode
        self.prompt_tokens = None
        self.output_ids = []
        self.first_token_at = self.first_text_at = self.ended_at = None

    def put(self, value):
        if self.ended_at is not None:
            raise ValueError("stream already ended")
        ids = value.reshape(-1).tolist()
        if self.prompt_tokens is None:
            self.prompt_tokens = len(ids)
            return
        if not ids:
            return
        now = self.clock()
        if self.first_token_at is None:
            self.first_token_at = now
        self.output_ids.extend(ids)
        if self.decode and self.first_text_at is None and self.decode(self.output_ids):
            self.first_text_at = self.clock()

    def end(self):
        self.ended_at = self.clock()

    def metrics(self):
        return {"input_tokens": self.prompt_tokens, "completion_tokens": len(self.output_ids),
                "first_generated_token_seconds": None if self.first_token_at is None else self.first_token_at-self.started,
                "first_nonempty_text_seconds": None if self.first_text_at is None else self.first_text_at-self.started}
