"""SQLite source of truth, reconstructible FAISS search, and versioned facts."""
from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

import numpy as np


class EpisodicMemory:
    def __init__(self, path, embedder, *, index_backend="faiss", clip_embedder=None, assets=None, max_records=10000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder, self.clip_embedder, self.assets = embedder, clip_embedder, assets
        if index_backend not in {"faiss", "numpy"}:
            raise ValueError("index backend must be faiss or numpy")
        if index_backend == "faiss":
            import faiss  # Fail explicitly; never silently call a fallback FAISS.
            self.faiss = faiss
        self.index_backend, self.max_records = index_backend, max_records
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute("""CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY, text TEXT NOT NULL, fact_key TEXT,
                importance REAL NOT NULL, created REAL NOT NULL, assets TEXT NOT NULL,
                vector BLOB NOT NULL, clip_vector BLOB, supersedes TEXT, active INTEGER NOT NULL)""")
            con.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT)")
            signature = json.dumps([embedder.name, embedder.dimension, getattr(clip_embedder, "name", None)])
            old = con.execute("SELECT value FROM config WHERE key='embedding'").fetchone()
            if old and old[0] != signature:
                raise ValueError("embedding model changed: use a new store or explicitly rebuild")
            con.execute("INSERT OR IGNORE INTO config VALUES ('embedding',?)", (signature,))

    def save(self, text, *, fact_key=None, importance=0.5, asset_ids=None, replace_id=None):
        text = text.strip()
        if not text or len(text) > 4000 or not math.isfinite(importance) or not 0 <= importance <= 1:
            raise ValueError("invalid memory text/importance")
        if fact_key is not None and (not fact_key.strip() or len(fact_key) > 120):
            raise ValueError("fact key must be 1..120 characters")
        asset_ids = list(asset_ids or [])
        if len(asset_ids) > 6:
            raise ValueError("at most six assets")
        clip_vector = None
        for asset_id in asset_ids:
            if self.assets is None:
                raise ValueError("asset store required")
            info = self.assets.info(asset_id)
            if self.clip_embedder and info["kind"] == "image" and clip_vector is None:
                clip_vector = self.clip_embedder.encode_image(info["path"]).tobytes()
        vector = self.embedder.encode(text).tobytes()
        candidate = self.search(text, limit=1)
        candidate_id = candidate[0]["id"] if candidate and candidate[0]["similarity"] > 0.88 else None
        ident = uuid.uuid4().hex
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute("BEGIN IMMEDIATE")
            if con.execute("SELECT count(*) FROM memories").fetchone()[0] >= self.max_records:
                raise ValueError("memory record budget exhausted")
            if replace_id:
                old = con.execute("SELECT fact_key,active FROM memories WHERE id=?", (replace_id,)).fetchone()
                if not old or not old[1] or not fact_key or old[0] != fact_key:
                    raise ValueError("replacement requires same explicit fact_key and active old ID")
                con.execute("UPDATE memories SET active=0 WHERE id=?", (replace_id,))
            con.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,1)", (
                ident, text, fact_key, importance, time.time(), json.dumps(asset_ids), vector, clip_vector, replace_id
            ))
        return {"id": ident, "supersedes": replace_id, "similar_candidate": candidate_id,
                "verified": False, "note": "Model-generated memories are unverified; similarity never overwrites a fact."}

    def search(self, query, *, limit=5, now=None, decay_per_day=0.02):
        if not isinstance(query, str) or not query.strip() or len(query) > 4000 or not 1 <= limit <= 20:
            raise ValueError("invalid query/limit")
        if not math.isfinite(decay_per_day) or decay_per_day < 0:
            raise ValueError("invalid decay")
        with closing(sqlite3.connect(self.path)) as con, con:
            con.row_factory = sqlite3.Row
            rows = con.execute("SELECT * FROM memories WHERE active=1 ORDER BY created,id").fetchall()
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
        query_encoder = getattr(self.embedder, "encode_query", self.embedder.encode)
        q = query_encoder(query)
        if self.index_backend == "faiss":
            index = self.faiss.IndexFlatIP(self.embedder.dimension)
            index.add(matrix)
            distances, indices = index.search(q[None, :], len(rows))
            similarities = np.zeros(len(rows), dtype=np.float32)
            similarities[indices[0]] = distances[0]
        else:
            similarities = matrix @ q
        clip_q = self.clip_embedder.encode(query) if self.clip_embedder else None
        now = time.time() if now is None else now
        results = []
        for i, row in enumerate(rows):
            similarity = float(similarities[i])
            if clip_q is not None and row["clip_vector"] is not None:
                # Late fusion of comparable cosine scores, not incompatible vector coordinates.
                clip_similarity = float(np.frombuffer(row["clip_vector"], np.float32) @ clip_q)
                similarity = 0.7 * similarity + 0.3 * clip_similarity
            age_days = max(0, now - row["created"]) / 86400
            score = 0.65 * similarity + 0.20 * math.exp(-decay_per_day * age_days) + 0.15 * row["importance"]
            results.append({"id": row["id"], "text": row["text"], "fact_key": row["fact_key"],
                            "asset_ids": json.loads(row["assets"]), "similarity": similarity,
                            "score": score, "created": row["created"], "verified": False})
        return sorted(results, key=lambda x: (-x["score"], x["id"]))[:limit]
