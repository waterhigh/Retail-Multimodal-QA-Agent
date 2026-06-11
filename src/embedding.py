import hashlib
import math
from typing import Iterable, List, Sequence

from .config import CLIP_MODEL_NAME, EMBEDDING_BACKEND, EMBEDDING_DIM
from .text_utils import tokenize


Vector = List[float]


def l2_normalize(values: Sequence[float]) -> Vector:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0:
        return [0.0 for _ in values]
    return [float(v) / norm for v in values]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class EmbeddingBackend:
    name = "base"

    def encode_texts(self, texts: Iterable[str]) -> List[Vector]:
        raise NotImplementedError


class HashEmbeddingBackend(EmbeddingBackend):
    """Deterministic local fallback used when CLIP/SigLIP dependencies are absent."""

    name = "hash"

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    def encode_texts(self, texts: Iterable[str]) -> List[Vector]:
        return [self._encode_one(text) for text in texts]

    def _encode_one(self, text: str) -> Vector:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        return l2_normalize(vec)


class SentenceTransformerClipBackend(EmbeddingBackend):
    """Optional CLIP/SigLIP-like text encoder via sentence-transformers."""

    name = "clip"

    def __init__(self, model_name: str = CLIP_MODEL_NAME):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode_texts(self, texts: Iterable[str]) -> List[Vector]:
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, vector)) for vector in vectors]


def get_embedding_backend() -> EmbeddingBackend:
    if EMBEDDING_BACKEND in {"clip", "siglip", "auto"}:
        try:
            return SentenceTransformerClipBackend()
        except Exception as exc:
            if EMBEDDING_BACKEND in {"clip", "siglip"}:
                print(f"Failed to load {EMBEDDING_BACKEND} backend, using hash fallback: {exc}")
    return HashEmbeddingBackend()

