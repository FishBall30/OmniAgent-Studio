"""Content-addressed, local-only image/video assets with durable metadata."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from PIL import Image


class AssetStore:
    def __init__(self, root: str | Path, max_assets: int = 1000):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "assets.sqlite3"
        self.max_assets = max_assets
        with closing(sqlite3.connect(self.db)) as con, con:
            con.execute("""CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY, suffix TEXT NOT NULL, kind TEXT NOT NULL,
                created REAL NOT NULL, metadata TEXT NOT NULL)""")

    def add_file(self, path: str | Path, metadata: dict | None = None) -> str:
        """Only trusted host/UI code may call this; model tools accept IDs only."""
        path = Path(path)
        limit = 100 * 1024 * 1024
        if not path.is_file() or path.stat().st_size > limit:
            raise ValueError("asset missing or over 100 MiB")
        return self.add_bytes(path.read_bytes(), path.suffix, metadata)

    def add_bytes(self, data: bytes, suffix: str, metadata: dict | None = None) -> str:
        suffix = suffix.lower()
        if not data or len(data) > 100 * 1024 * 1024:
            raise ValueError("asset must be 1 byte to 100 MiB")
        if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            if len(data) > 20 * 1024 * 1024:
                raise ValueError("image exceeds 20 MiB")
            with Image.open(io.BytesIO(data)) as image:
                if image.width * image.height > 20_000_000:
                    raise ValueError("image exceeds 20 million pixels")
                actual = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
                if image.format not in actual:
                    raise ValueError("unsupported image format")
                suffix = actual[image.format]
                image.verify()
            kind = "image"
        elif suffix in {".mp4", ".avi", ".mov", ".mkv"}:
            kind = "video"
        else:
            raise ValueError("supported assets: PNG, JPEG, WebP, MP4, AVI, MOV, MKV")
        asset_id = hashlib.sha256(data).hexdigest()
        with closing(sqlite3.connect(self.db)) as con, con:
            existing = con.execute("SELECT id FROM assets WHERE id=?", (asset_id,)).fetchone()
            if existing:
                return asset_id
            if con.execute("SELECT count(*) FROM assets").fetchone()[0] >= self.max_assets:
                raise ValueError("asset count budget exhausted")
            target = self.root / (asset_id + suffix)
            fd, temporary = tempfile.mkstemp(dir=self.root, suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            con.execute("INSERT INTO assets VALUES (?,?,?,?,?)", (
                asset_id, suffix, kind, time.time(), json.dumps(metadata or {}, ensure_ascii=False)
            ))
        return asset_id

    def info(self, asset_id: str) -> dict:
        if not re.fullmatch(r"[a-f0-9]{64}", asset_id):
            raise ValueError("invalid asset ID")
        with closing(sqlite3.connect(self.db)) as con, con:
            row = con.execute("SELECT suffix,kind,created,metadata FROM assets WHERE id=?", (asset_id,)).fetchone()
        if row is None:
            raise ValueError("unknown asset ID")
        path = (self.root / (asset_id + row[0])).resolve()
        if path.parent != self.root or not path.is_file():
            raise ValueError("asset unavailable or outside store")
        return {"asset_id": asset_id, "path": str(path), "kind": row[1],
                "created": row[2], "metadata": json.loads(row[3])}

    def image_content(self, asset_id: str) -> dict:
        info = self.info(asset_id)
        if info["kind"] != "image":
            raise ValueError("video must be sampled into frames first")
        path = Path(info["path"])
        media = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}[path.suffix]
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{encoded}"}}
