#The shared retrieval benchmark for Experiments A, B and C
from __future__ import annotations

import time
from collections import defaultdict
from typing import Callable

from qa.data import is_answerable
from qa.evaluation.retrieval_metrics import evaluate_retrieval, expected_random_recall_at_k
from qa.retrieval.base import Retriever

RANKING_DEPTH = 100  # results kept per question; MRR ignores ranks beyond 100 (adds < 0.01)

def answerable_questions(examples) -> list[dict]:
    return [example for example in examples if is_answerable(example)]

#Ranked passage ids per question + total search time in seconds.
def _rank(retriever: Retriever, questions: list[dict]) -> tuple[dict[str, list[str]], float]:
    start = time.perf_counter()
    rankings = {
        q["id"]: [pid for pid, _ in retriever.search(q["question"], k=RANKING_DEPTH)]
        for q in questions
    }
    return rankings, time.perf_counter() - start

def run_document_level(make_retriever: Callable[[], Retriever], questions: list[dict], passages: list[dict], gold_passage_by_question: dict[str, str],) -> dict:
    passages_by_title = defaultdict(list)
    for passage in passages:
        passages_by_title[passage["title"]].append(passage)
    questions_by_title = defaultdict(list)
    for question in questions:
        questions_by_title[question["title"]].append(question)
    
    rankings, index_seconds, search_seconds, random_recall_at_1 = {}, 0.0, 0.0, []
    for title, article_questions in questions_by_title.items():
        pool = passages_by_title[title]
        retriever = make_retriever()
        start = time.perf_counter()
        retriever.index(pool)
        index_seconds += time.perf_counter() - start
        article_rankings, seconds = _rank(retriever, article_questions)
        rankings.update(article_rankings)
        search_seconds += seconds
        random_recall_at_1 += [expected_random_recall_at_k(len(pool), 1)] * len(article_questions)
    results = evaluate_retrieval(rankings, gold_passage_by_question)
    results["expected_random_recall@1"] = sum(random_recall_at_1) / len(random_recall_at_1)
    results["index_seconds"] = index_seconds
    results["ms_per_question"] = 1000 * search_seconds / len(questions)
    return results

def run_collection_level(make_retriever: Callable[[], Retriever],questions: list[dict],passages: list[dict],gold_passage_by_question: dict[str, str],) -> dict:
    retriever = make_retriever()
    start = time.perf_counter()
    retriever.index(passages)
    index_seconds = time.perf_counter() - start
    rankings, search_seconds = _rank(retriever, questions)
    
    results = evaluate_retrieval(rankings, gold_passage_by_question)
    results["expected_random_recall@1"] = expected_random_recall_at_k(len(passages), 1)
    results["index_seconds"] = index_seconds
    results["ms_per_question"] = 1000 * search_seconds / len(questions)
    return results