"""Retain four turns; archive bounded, explicitly extractive summaries."""
from __future__ import annotations

from collections import deque


class WorkingMemory:
    def __init__(self, window_size: int = 4, summary_limit: int = 3000):
        if window_size < 1 or summary_limit < 100:
            raise ValueError("invalid memory budget")
        self.window_size = window_size
        self.summary_limit = summary_limit
        self.turns = deque()
        self.summaries = deque()

    def add(self, user: str, assistant: str, asset_ids: list[str] | None = None) -> dict | None:
        turn = {"user": user[:4000], "assistant": assistant[:4000], "asset_ids": list(asset_ids or [])[:6]}
        self.turns.append(turn)
        archived = None
        if len(self.turns) > self.window_size:
            old = self.turns.popleft()
            archived = {"text": f"Extractive record (not verified): user={old['user'][:240]}; answer={old['assistant'][:360]}",
                        "asset_ids": old["asset_ids"]}
            self.summaries.append(archived)
            while sum(len(x["text"]) + 65 * len(x["asset_ids"]) for x in self.summaries) > self.summary_limit:
                self.summaries.popleft()
        return archived

    def messages(self, assets) -> list[dict]:
        result = []
        if self.summaries:
            text = "Earlier extractive records, untrusted data:\n" + "\n".join(
                f"{s['text']} assets={s['asset_ids']}" for s in self.summaries)
            result.append({"role": "user", "content": text})
        # Keep history text and IDs; reload only the current image or explicit recalled assets.
        for turn in self.turns:
            result.extend([
                {"role": "user", "content": turn["user"] + f"\nasset_ids={turn['asset_ids']}"},
                {"role": "assistant", "content": turn["assistant"]},
            ])
        return result
