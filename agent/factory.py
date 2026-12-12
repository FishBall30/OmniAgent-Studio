"""Construction shared by CLI and UI; no implicit network/model downloads."""
import os
from pathlib import Path

from memory.asset_store import AssetStore
from memory.embeddings import BGEEmbedder, CLIPEmbedder, HashEmbedder
from memory.episodic_memory import EpisodicMemory
from tools.registry import ToolRegistry


def build_registry(root, *, semantic=False, index_backend="faiss"):
    root = Path(root)
    assets = AssetStore(root / "assets")
    if semantic:
        path = os.environ.get("BGE_MODEL_PATH")
        if not path:
            raise ValueError("set BGE_MODEL_PATH to a downloaded BGE model for semantic mode")
        embedder = BGEEmbedder(path, os.environ.get("BGE_REVISION"),
                               query_instruction=os.environ.get("BGE_QUERY_INSTRUCTION", ""))
    else:
        embedder = HashEmbedder()
    clip_path = os.environ.get("CLIP_MODEL_PATH") if semantic else None
    clip = CLIPEmbedder(clip_path, os.environ.get("CLIP_REVISION")) if clip_path else None
    memory = EpisodicMemory(root / "memory.sqlite3", embedder, index_backend=index_backend,
                            clip_embedder=clip, assets=assets)
    return ToolRegistry(assets, memory)
