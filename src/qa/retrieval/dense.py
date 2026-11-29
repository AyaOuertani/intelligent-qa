#Experiment C2: Sentence-BERT bi-encoder retriever.
from __future__ import annotations

from functools import lru_cache

import numpy as np

from qa.retrieval.base import Retriever



@lru_cache(maxsize=None)
def load_sentence_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class SentenceEmbeddingRetriever(Retriever):
    def __init__(self, model_name: str, encoder=None, batch_size: int = 64):
        self.model_name = model_name
        self.encoder = encoder if encoder is not None else load_sentence_model(model_name)
        self.batch_size = batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True: unit vectors, so dot product = cosine similarity
        return self.encoder.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )

    def _build_index(self, texts: list[str]) -> None:
        self.passage_embeddings = self._encode(texts)

    def _score(self, question: str) -> np.ndarray:
        return self.passage_embeddings @ self._encode([question])[0]