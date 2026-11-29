import math

import pytest

from qa.preprocessing import LexicalPreprocessingConfig
from qa.retrieval.bm25 import Bm25Retriever

PLAIN = LexicalPreprocessingConfig(remove_stopwords=False)  # no stopwords, no stemming: easy to check by hand


def passages(*texts):
    return [{"passage_id": f"p{i}", "title": "T", "context": t} for i, t in enumerate(texts)]


def test_score_matches_hand_calculation():
    # N = 2 passages, lengths 3 and 2 -> avgdl = 2.5; "cat": tf = 2 in p0, df = 1
    # IDF  = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln(2)
    # norm = k1 * (1 - b + b * 3 / 2.5) = 1.2 * (0.25 + 0.9) = 1.38
    # score(p0) = ln(2) * 2 * 2.2 / (2 + 1.38)
    retriever = Bm25Retriever(PLAIN, k1=1.2, b=0.75)
    retriever.index(passages("cat cat dog", "dog bird"))
    results = dict(retriever.search("cat", k=2))
    assert results["p0"] == pytest.approx(math.log(2) * 2 * 2.2 / 3.38)
    assert results["p1"] == 0.0


def test_term_frequency_saturates():
    # b = 0 removes the length effect, so only tf changes between passages.
    # Score per term is idf * tf*(k1+1)/(tf+k1): it can never exceed idf*(k1+1).
    retriever = Bm25Retriever(PLAIN, k1=1.2, b=0.0)
    retriever.index(passages("cat", "cat " * 10, "dog"))
    results = dict(retriever.search("cat", k=3))
    assert results["p1"] > results["p0"]  # more occurrences still help...
    assert results["p1"] / results["p0"] < 2.2  # ...but 10x the tf gives far less than 10x the score


def test_b_zero_ignores_length_and_b_one_penalises_long_passages():
    texts = ("cat dog", "cat dog bird fish lion tiger")  # same tf for "cat", different lengths
    no_length = Bm25Retriever(PLAIN, b=0.0)
    no_length.index(passages(*texts))
    scores = dict(no_length.search("cat", k=2))
    assert scores["p0"] == pytest.approx(scores["p1"])

    full_length = Bm25Retriever(PLAIN, b=1.0)
    full_length.index(passages(*texts))
    scores = dict(full_length.search("cat", k=2))
    assert scores["p0"] > scores["p1"]  # the shorter passage wins


def test_word_in_every_passage_still_has_positive_idf():
    # Original Okapi IDF would be negative here; the Lucene variant stays positive.
    retriever = Bm25Retriever(PLAIN)
    retriever.index(passages("beyonce sang", "beyonce acted"))
    assert all(score > 0 for _, score in retriever.search("beyonce", k=2))


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        Bm25Retriever(PLAIN, b=1.5)