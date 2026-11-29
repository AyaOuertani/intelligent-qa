#Experiment A: TF-IDF + cosine similarity retriever

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from qa.preprocessing import LexicalPreprocessingConfig, preprocess_for_lexical_retrieval
from qa.retrieval.base import Retriever

class TfidfRetriever(Retriever):
    def __init__(self, preprocessing: LexicalPreprocessingConfig = LexicalPreprocessingConfig(), use_bigrams: bool = False, sublinear_tf: bool = False,):
        self.preprocessing = preprocessing
        self.use_bigrams = use_bigrams
        self.sublinear_tf = sublinear_tf

    #Our M2 preprocessing (+ optional bigrams), used for passages AND questions.
    def _terms(self, text: str) -> list[str]:
        tokens = preprocess_for_lexical_retrieval(text, self.preprocessing)
        if self.use_bigrams:
            tokens = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        return tokens

    def _build_index(self, texts: list[str]) -> None:
        self.vectorizer = TfidfVectorizer(
            analyzer=self._terms, sublinear_tf=self.sublinear_tf, norm="l2")
        self.passage_matrix = self.vectorizer.fit_transform(texts) #IDF learned from THIS pool only
    
    def _score(self, question: str) -> np.ndarray:
        question_vector = self.vectorizer.transform([question])
        return(self.passage_matrix @ question_vector.T).toarray().ravel()
    