#Experiment B: BM25 retriever
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from qa.preprocessing import LexicalPreprocessingConfig, preprocess_for_lexical_retrieval
from qa.retrieval.base import Retriever


class Bm25Retriever(Retriever):
    def __init__(
        self,
        preprocessing: LexicalPreprocessingConfig = LexicalPreprocessingConfig(stem=True),
        use_bigrams: bool = False,
        k1: float = 1.2,
        b: float = 0.75,
    ):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("need k1 >= 0 and 0 <= b <= 1")
        self.preprocessing = preprocessing
        self.use_bigrams = use_bigrams
        self.k1 = k1
        self.b = b

    #Same terms as TfidfRetriever, so the comparison only changes the weighting.
    def _terms(self, text: str) -> list[str]:
        tokens = preprocess_for_lexical_retrieval(text, self.preprocessing)
        if self.use_bigrams:
            tokens = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        return tokens

    def _build_index(self, texts: list[str]) -> None:
        # 1. raw counts: one row per passage, one column per term, value = tf(t, d)
        self.vectorizer = CountVectorizer(analyzer=self._terms)
        counts = self.vectorizer.fit_transform(texts).tocsr()
        n_passages = counts.shape[0]

        # 2. statistics of the pool
        document_frequency = np.bincount(counts.indices, minlength=counts.shape[1])
        idf = np.log(1 + (n_passages - document_frequency + 0.5) / (document_frequency + 0.5))
        passage_lengths = np.asarray(counts.sum(axis=1)).ravel()
        average_length = passage_lengths.mean() or 1.0  # guard: pool of empty passages

        # 3. BM25 weight of every (passage, term) pair, computed once at indexing time.
        #    counts.data holds the non-zero tf values; rows[i] is the passage of data[i].
        rows = np.repeat(np.arange(n_passages), np.diff(counts.indptr))
        tf = counts.data.astype(float)
        length_factor = self.k1 * (1 - self.b + self.b * passage_lengths / average_length)
        weights = idf[counts.indices] * tf * (self.k1 + 1) / (tf + length_factor[rows])
        self.weight_matrix = csr_matrix((weights, counts.indices, counts.indptr), shape=counts.shape)

    def _score(self, question: str) -> np.ndarray:
        # question term counts; a term asked twice counts twice, as in the original Okapi BM25
        question_counts = self.vectorizer.transform([question])
        return (self.weight_matrix @ question_counts.transpose()).toarray().ravel()