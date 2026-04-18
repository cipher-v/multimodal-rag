import os
import re
import zlib
from pathlib import Path

import numpy as np


TOKEN_RE = re.compile(r"[a-z0-9']+")


class EmbeddingService:
    def __init__(self, model_name: str, hashed_dimensions: int, cache_root: Path) -> None:
        self.model_name = model_name
        self.hashed_dimensions = hashed_dimensions
        self.cache_root = cache_root
        self._model = None
        self.mode = "hashed"

        try:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
            os.environ.setdefault("HF_HOME", str(cache_root))
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_root))
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                model_name,
                cache_folder=str(cache_root),
                local_files_only=True,
            )
            self.mode = "sentence-transformers"
        except Exception:
            self._model = None

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.hashed_dimensions), dtype=np.float32)

        if self._model is not None:
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(vectors, dtype=np.float32)

        return np.vstack([self._encode_hashed(text) for text in texts]).astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_texts([text])[0]

    def _encode_hashed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.hashed_dimensions, dtype=np.float32)
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return vector

        for token in tokens:
            index = zlib.crc32(token.encode("utf-8")) % self.hashed_dimensions
            vector[index] += 1.0

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector
