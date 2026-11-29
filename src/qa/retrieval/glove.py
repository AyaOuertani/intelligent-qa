#Experiment C1: averaged GloVe word vectors
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from qa.preprocessing import LexicalPreprocessingConfig, preprocess_for_lexical_retrieval
from qa.retrieval.base import Retriever

GLOVE_MODEL_NAME = "glove-wiki-gigaword-100"  # 400k words, 100 dimensions, about 130 MB


#Download once (cached in ~/gensim-data), then load as gensim KeyedVectors
def load_glove(name: str = GLOVE_MODEL_NAME):
    import gensim.downloader

    return gensim.downloader.load(name)


class AveragedWordVectorRetriever(Retriever):
    def __init__(
        self,
        word_vectors,
        preprocessing: LexicalPreprocessingConfig = LexicalPreprocessingConfig(),
        idf_weighting: bool = True,
    ):
        self.word_vectors = word_vectors
        self.preprocessing = preprocessing
        self.idf_weighting = idf_weighting

    #Same smoothed IDF as scikit-learn; a word unseen in the pool gets the highest IDF
    def _idf(self, word: str) -> float:
        if not self.idf_weighting:
            return 1.0
        df = self.document_frequency.get(word, 0)
        return math.log((1 + self.n_passages) / (1 + df)) + 1

    #IDF-weighted mean of the word vectors, scaled to length 1.
    def _embed(self, text: str) -> np.ndarray:
        words = [w for w in preprocess_for_lexical_retrieval(text, self.preprocessing) if w in self.word_vectors]
        if not words:
            return np.zeros(self.word_vectors.vector_size)
        weights = np.array([self._idf(w) for w in words])
        vectors = np.stack([self.word_vectors[w] for w in words])
        mean = (weights[:, None] * vectors).sum(axis=0) / weights.sum()
        return mean / (np.linalg.norm(mean) or 1.0)

    def _build_index(self, texts: list[str]) -> None:
        self.n_passages = len(texts)
        self.document_frequency = Counter(
            word for text in texts for word in set(preprocess_for_lexical_retrieval(text, self.preprocessing))
        )
        self.passage_vectors = np.stack([self._embed(text) for text in texts])

    def _score(self, question: str) -> np.ndarray:
        return self.passage_vectors @ self._embed(question)  # unit vectors: dot product = cosine