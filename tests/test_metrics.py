import pytest

from qa.evaluation.qa_metrics import evaluate_answers, exact_match, normalize_answer, token_f1
from qa.evaluation.retrieval_metrics import (
    evaluate_retrieval,
    expected_random_recall_at_k,
    reciprocal_rank,
    recall_at_k,
)

RANKING = ["p7", "p3", "p1", "p9"] # retriever output, best first; the gold passage is p1 (rank 3)

#retrieval 

def test_recall_at_k():
    assert recall_at_k(RANKING, "p1", k=1) == 0.0  # p1 not in [p7]
    assert recall_at_k(RANKING, "p1", k=3) == 1.0  # p1 in [p7, p3, p1]

def test_evaluate_retrieval_averages_over_questions():
    rankings = {"q1": ["a", "b"], "q2": ["c", "d"]}
    gold = {"q1": "a", "q2": "d"}  # q1 found at rank 1, q2 at rank 2
    results = evaluate_retrieval(rankings, gold, ks=(1, 2))
    assert results["recall@1"] == 0.5  # (1 + 0) / 2
    assert results["recall@2"] == 1.0  # (1 + 1) / 2
    assert results["precision@2"] == 0.5  # 1.0 / 2
    assert results["mrr"] == pytest.approx(0.75)  # (1/1 + 1/2) / 2

def test_random_baseline():
    assert expected_random_recall_at_k(pool_size=40, k=1) == pytest.approx(0.025)  # 1/40
    assert expected_random_recall_at_k(pool_size=3, k=5) == 1.0  # k larger than the pool

#answer
def test_normalization_follows_squad():
    assert normalize_answer("The Eiffel  Tower!") == "eiffel tower"

def test_exact_match_ignores_case_punctuation_and_articles():
    assert exact_match("the 1990s.", "1990s") == 1.0
    assert exact_match("late 1990s", "1990s") == 0.0

def test_token_f1_gives_partial_credit():
    # prediction: in, late, 1990s (3 words) / gold: late, 1990s (2 words) / shared: 2
    # precision 2/3, recall 2/2 -> F1 = 2*(2/3)*1 / (2/3 + 1) = 0.8
    assert token_f1("in the late 1990s", "the late 1990s") == pytest.approx(0.8)
    assert token_f1("Paris", "London") == 0.0
    
def test_no_answer_scoring():
    assert token_f1("", "") == 1.0  # correctly abstained
    assert token_f1("1956", "") == 0.0  # answered an unanswerable question
    assert token_f1("", "1956") == 0.0  # abstained on an answerable question

def test_evaluate_answers_splits_hasans_and_noans():
    examples = [
        {"id": "q1", "answers": {"text": ["1956", "in 1956"], "answer_start": [0, 0]}},
        {"id": "q2", "answers": {"text": ["Paris"], "answer_start": [0]}},
        {"id": "q3", "answers": {"text": [], "answer_start": []}},
        {"id": "q4", "answers": {"text": [], "answer_start": []}},
    ]
    predictions = {"q1": "in 1956", "q2": "London", "q3": "", "q4": "Rome"}
    results = evaluate_answers(examples, predictions)
    # HasAns: q1 exact (matches 2nd gold) = 1, q2 = 0  -> 50%
    # NoAns:  q3 abstained = 1, q4 answered = 0         -> 50%
    assert results["HasAns_exact"] == 50.0 and results["NoAns_exact"] == 50.0
    assert results["exact"] == 50.0  # (1 + 0 + 1 + 0) / 4
    assert results["balanced_f1"] == 50.0  # (50 + 50) / 2


def test_missing_prediction_is_an_error():
    examples = [{"id": "q1", "answers": {"text": ["x"], "answer_start": [0]}}]
    with pytest.raises(KeyError):
        evaluate_answers(examples, {})