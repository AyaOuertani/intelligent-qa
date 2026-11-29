#The common interface every retriever follows
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

#index() once per passage pool, then search() once per question.
class Retriever(ABC):
    
    #Store the pool
    def index(self, passages: list[dict]) -> None:
        if not passages:
            raise ValueError("cannot index an empty passage pool")
        self.passage_ids = [p["passage_id"] for p in passages]
        self._build_index([p["context"] for p in passages])

    @abstractmethod
    #Turn passage texts into whatever the method needs
    def _build_index(self, texts: list[str]) -> None:
        ... #Ellipsis means "intentionally empty".
    #One relevance score per indexed passage, same order as self.passage_ids
    @abstractmethod
    def _score(self, question: str) -> np.ndarray:
        ...
    #The k best passages as (passage_id, score), highest score first
    def search(self, question: str, k: int = 10) -> list[tuple[str, float]]:
        scores = self._score(question)
        best_first = np.argsort(-scores, kind="stable")[:k]
        return [(self.passage_ids[i], float(scores[i])) for i in best_first]