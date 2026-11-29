#Random baseline: ranks passages in random order

from __future__ import annotations

import numpy as np

from qa.retrieval.base import Retriever


class RandomRetriever(Retriever):
    def __init__(self, seed: int = 42):
        self.random_generator = np.random.default_rng(seed)

    def _build_index(self, texts: list[str]) -> None:
        self.n_passages = len(texts)

    def _score(self, question: str) -> np.ndarray:
        return self.random_generator.random(self.n_passages)  # ignores the question on purpose