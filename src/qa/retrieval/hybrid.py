#C3: hybrid retrieval with Reciprocal Rank Fusion 
from __future__ import annotations

import numpy as np

from qa.retrieval.base import Retriever


class ReciprocalRankFusionRetriever(Retriever):
    def __init__(self, retrievers: list[Retriever], c: int = 60):
        self.retrievers = retrievers
        self.c = c

    def index(self, passages: list[dict]) -> None:
        for retriever in self.retrievers:
            retriever.index(passages)
        self.passage_ids = self.retrievers[0].passage_ids

    def _build_index(self, texts: list[str]) -> None:  # not used: index() is overridden
        raise NotImplementedError

    def _score(self, question: str) -> np.ndarray:
        fused = np.zeros(len(self.passage_ids))
        for retriever in self.retrievers:
            order = np.argsort(-retriever._score(question), kind="stable")  # passage indices, best first
            ranks = np.empty(len(order))
            ranks[order] = np.arange(1, len(order) + 1)  # rank of each passage, starting at 1
            fused += 1.0 / (self.c + ranks)
        return fused