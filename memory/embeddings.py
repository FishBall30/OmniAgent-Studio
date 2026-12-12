"""Explicit embedding backends; test hashes are NOT semantic embeddings."""
from __future__ import annotations

import hashlib
import re

import numpy as np


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm <= 0:
        raise ValueError("embedding must be finite and nonzero")
    return vector / norm


class HashEmbedder:
    name = "hash-lexical-test-only-v1"
    dimension = 256

    def encode(self, text: str):
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in re.findall(r"[\w]+|[^\s]", text.lower()):
            digest = hashlib.sha256(token.encode()).digest()
            vector[int.from_bytes(digest[:4], "little") % self.dimension] += 1
        return normalize(vector)


class BGEEmbedder:
    def __init__(self, model_path: str, revision: str | None = None, *, query_instruction: str = ""):
        if not isinstance(query_instruction, str) or len(query_instruction) > 512:
            raise ValueError("query instruction must be a string of at most 512 characters")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_path, revision=revision, trust_remote_code=False)
        self.query_instruction = query_instruction
        self.name = f"bge:{model_path}@{revision or 'local-or-unpinned'}"
        if query_instruction:
            self.name += ':query-sha256=' + hashlib.sha256(query_instruction.encode()).hexdigest()
        self.dimension = self.model.get_sentence_embedding_dimension()

    def encode(self, text: str):
        return normalize(self.model.encode(text, normalize_embeddings=True))

    def encode_query(self, text: str):
        """Apply a retrieval instruction only to queries, never stored passages."""
        return self.encode(self.query_instruction + text)


class CLIPEmbedder:
    """An independent CLIP space; never combine coordinates with BGE vectors."""
    def __init__(self, model_path: str, revision: str | None = None):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(model_path, revision=revision).eval()
        self.processor = CLIPProcessor.from_pretrained(model_path, revision=revision)
        self.name = f"clip:{model_path}@{revision or 'local-or-unpinned'}"
        self.dimension = self.model.config.projection_dim

    def encode(self, text: str):
        import torch
        with torch.inference_mode():
            inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True)
            return normalize(self.model.get_text_features(**inputs)[0].cpu().numpy())

    def encode_image(self, path: str):
        import torch
        from PIL import Image
        with Image.open(path) as image, torch.inference_mode():
            inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
            return normalize(self.model.get_image_features(**inputs)[0].cpu().numpy())
