"""Retrieval metrics: did we find the right passage?"""

from __future__ import annotations

#1.0 if the gold passage is among the first k results, else 0.0
def recall_at_k(ranked_passage_ids: list[str], gold_passage_id: str, k: int) -> float:
    if k < 1 :
        raise ValueError("k must be >= 1")
    return float(gold_passage_id in ranked_passage_ids[:k])

#Share of the first k results that are relevant. With one gold passage: recall@k / k.
def precision_at_k(ranked_passage_ids: list[str], gold_passage_id: str, k: int) -> float:
    return recall_at_k(ranked_passage_ids, gold_passage_id, k) / k

#1 / (position of the gold passage), counting from 1; 0.0 if it was not returned.
def reciprocal_rank(ranked_passage_ids: list[str], gold_passage_id: str) -> float:
    if gold_passage_id not in ranked_passage_ids:
        return 0.0
    return 1.0 / (ranked_passage_ids.index(gold_passage_id) + 1)

#Recall@k of a retriever that ranks the pool in random order: k chances out of pool_size.
def expected_random_recall_at_k(pool_size: int, k: int) -> float:
    if pool_size < 1 :
        raise ValueError("pool_size must be >= 1")
    return min(k, pool_size)/pool_size

#Average each metric over all questions
def evaluate_retrieval(rankings: dict[str, list[str]],gold_passage_by_question: dict[str, str],ks: tuple[int, ...] = (1, 5, 10),) -> dict[str, float]:
    question_ids = list(rankings)
    if not question_ids:
        raise ValueError("no rankings to evaluate")
    n = len(question_ids)
    results: dict[str, float]= {"questions": n}
    for k in ks : 
        results[f"recall@{k}"] = sum(recall_at_k(rankings[q], gold_passage_by_question[q], k) for q in question_ids) / n
        results[f"precision@{k}"]= results[f"recall@{k}"] / k
        results["mrr"] = sum(reciprocal_rank(rankings[q], gold_passage_by_question[q]) for q in question_ids) / n
    return results