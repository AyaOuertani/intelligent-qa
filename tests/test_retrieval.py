import pytest

from qa.evaluation.retrieval_benchmark import run_collection_level, run_document_level
from qa.preprocessing import LexicalPreprocessingConfig
from qa.retrieval.random_retriever import RandomRetriever
from qa.retrieval.tfidf import TfidfRetriever

STOPWORDS = frozenset({"the", "of", "is", "in", "was", "what", "when", "who", "a"})
PREP = LexicalPreprocessingConfig(stopwords=STOPWORDS)  # small list: tests run offline

PASSAGES = [
    {"passage_id": "AI__p0", "title": "AI", "context": "Artificial intelligence was founded as an academic discipline in 1956."},
    {"passage_id": "AI__p1", "title": "AI", "context": "Machine learning is a field of artificial intelligence."},
    {"passage_id": "Paris__p0", "title": "Paris", "context": "Paris is the capital of France."},
    {"passage_id": "Paris__p1", "title": "Paris", "context": "The Eiffel Tower is in Paris."},
]

def test_tfidf_ranks_the_matching_passage_first():
    retriever = TfidfRetriever(PREP)
    retriever.index(PASSAGES)
    assert retriever.search("What is the capital of France?", k=1)[0][0] == "Paris__p0"


def test_scores_are_sorted_and_k_is_respected():
    retriever = TfidfRetriever(PREP)
    retriever.index(PASSAGES)
    results = retriever.search("artificial intelligence in 1956", k=3)
    assert len(results) == 3
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0][0] == "AI__p0"  # shares "artificial", "intelligence" AND "1956"


def test_cosine_scores_are_between_0_and_1():
    retriever = TfidfRetriever(PREP)
    retriever.index(PASSAGES)
    assert all(0.0 <= score <= 1.0 + 1e-9 for _, score in retriever.search("Paris France", k=4))


def test_question_with_unknown_words_scores_zero_everywhere():
    retriever = TfidfRetriever(PREP)
    retriever.index(PASSAGES)
    assert all(score == 0.0 for _, score in retriever.search("zebra xylophone", k=4))


def test_bigrams_are_added_as_terms():
    retriever = TfidfRetriever(PREP, use_bigrams=True)
    assert retriever._terms("Eiffel Tower Paris") == ["eiffel", "tower", "paris", "eiffel tower", "tower paris"]


def test_random_retriever_is_reproducible_and_returns_every_passage():
    first, second = RandomRetriever(seed=1), RandomRetriever(seed=1)
    first.index(PASSAGES)
    second.index(PASSAGES)
    ranking = [pid for pid, _ in first.search("anything", k=10)]
    assert ranking == [pid for pid, _ in second.search("anything", k=10)]
    assert sorted(ranking) == sorted(p["passage_id"] for p in PASSAGES)


def test_empty_pool_is_rejected():
    with pytest.raises(ValueError):
        TfidfRetriever(PREP).index([])


def test_benchmark_runner_on_tiny_example():
    questions = [
        {"id": "q1", "title": "AI", "question": "When was artificial intelligence founded?"},
        {"id": "q2", "title": "Paris", "question": "What is the capital of France?"},
    ]
    gold = {"q1": "AI__p0", "q2": "Paris__p0"}
    for run in (run_document_level, run_collection_level):
        results = run(lambda: TfidfRetriever(PREP), questions, PASSAGES, gold)
        assert results["recall@1"] == 1.0 and results["mrr"] == 1.0
    # document level: each article has 2 passages -> random recall@1 = 1/2
    assert run_document_level(lambda: TfidfRetriever(PREP), questions, PASSAGES, gold)[
        "expected_random_recall@1"
    ] == 0.5