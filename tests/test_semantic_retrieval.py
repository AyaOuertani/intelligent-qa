#Tests for M6. Small fake vectors replace GloVe and Sentence-BERT so tests run offline in seconds
import numpy as np
import pytest

from qa.preprocessing import LexicalPreprocessingConfig
from qa.retrieval.base import Retriever
from qa.retrieval.dense import SentenceEmbeddingRetriever
from qa.retrieval.glove import AveragedWordVectorRetriever
from qa.retrieval.hybrid import ReciprocalRankFusionRetriever

PREP = LexicalPreprocessingConfig(stopwords=frozenset({"the", "was", "when", "did", "to"}))


class FakeWordVectors:
    vector_size = 3
    vectors = {
        "fame": [1.0, 0.0, 0.0], "popular": [0.9, 0.1, 0.0], "rose": [0.8, 0.0, 0.2],
        "album": [0.0, 1.0, 0.0], "released": [0.1, 0.9, 0.0],
        "born": [0.0, 0.0, 1.0], "houston": [0.0, 0.1, 0.9],
    }

    def __contains__(self, word):
        return word in self.vectors

    def __getitem__(self, word):
        return np.array(self.vectors[word])


PASSAGES = [
    {"passage_id": "p0", "context": "She rose to fame"},
    {"passage_id": "p1", "context": "The album was released"},
    {"passage_id": "p2", "context": "Born in Houston"},
]


def test_glove_finds_paraphrase_with_no_shared_word():
    # "popular" never appears in p0, but its vector is close to "fame" and "rose".
    retriever = AveragedWordVectorRetriever(FakeWordVectors(), PREP)
    retriever.index(PASSAGES)
    assert retriever.search("When did she become popular?", k=1)[0][0] == "p0"


def test_glove_question_with_unknown_words_scores_zero():
    retriever = AveragedWordVectorRetriever(FakeWordVectors(), PREP)
    retriever.index(PASSAGES)
    assert all(score == 0.0 for _, score in retriever.search("xylophone zebra", k=3))


class FakeSentenceEncoder:
    topics = ("fame", "album", "houston")

    def encode(self, texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True):
        vectors = np.array([[t.lower().count(w) for w in self.topics] for t in texts], dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


def test_dense_retriever_ranks_by_cosine():
    retriever = SentenceEmbeddingRetriever("fake", encoder=FakeSentenceEncoder())
    retriever.index(PASSAGES)
    results = retriever.search("Which album?", k=3)
    assert results[0] == ("p1", pytest.approx(1.0))


class FixedScoreRetriever(Retriever):
    def __init__(self, scores):
        self.scores = np.array(scores, dtype=float)

    def _build_index(self, texts):
        pass

    def _score(self, question):
        return self.scores


def test_rrf_combines_ranks_not_scores():
    fused = ReciprocalRankFusionRetriever(
        [FixedScoreRetriever([900, 500, 100]), FixedScoreRetriever([0.1, 0.9, 0.5])], c=0
    )
    fused.index(PASSAGES)
    results = fused.search("anything", k=3)
    assert [pid for pid, _ in results] == ["p1", "p0", "p2"]
    assert results[0][1] == pytest.approx(1.5)