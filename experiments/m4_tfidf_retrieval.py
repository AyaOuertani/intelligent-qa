import json
from pathlib import Path

import pandas as pd

from qa.data import build_passage_pool, load_split_definition, load_squad_v2
from qa.evaluation.retrieval_benchmark import (
    answerable_questions,
    run_collection_level,
    run_document_level,
)
from qa.preprocessing import LexicalPreprocessingConfig as Prep
from qa.retrieval.random_retriever import RandomRetriever
from qa.retrieval.tfidf import TfidfRetriever

RESULTS_PATH = Path("experiments/results/m4_tfidf_validation.json")

RETRIEVERS = {
    "random baseline": lambda: RandomRetriever(seed=42),
    "A1 lowercase only": lambda: TfidfRetriever(Prep(fold_accents=False, remove_stopwords=False)),
    "A2 + accent folding": lambda: TfidfRetriever(Prep(remove_stopwords=False)),
    "A3 + stopword removal": lambda: TfidfRetriever(Prep()),
    "A4 + Porter stemming": lambda: TfidfRetriever(Prep(stem=True)),
    "A5 A4 + bigrams": lambda: TfidfRetriever(Prep(stem=True), use_bigrams=True),
    "A6 A4 + sublinear tf": lambda: TfidfRetriever(Prep(stem=True), sublinear_tf=True),
    "A7 A4 + bigrams + sublinear tf": lambda: TfidfRetriever(Prep(stem=True), use_bigrams=True, sublinear_tf=True),
}
SHOWN_COLUMNS = ["recall@1", "recall@5", "recall@10", "mrr", "expected_random_recall@1", "ms_per_question"]

def load_validation_benchmark():
    squad = load_squad_v2()
    validation_titles = set(load_split_definition("configs/squad_v2_article_splits.json")["validation_titles"])
    validation = squad["train"].filter(lambda ex: ex["title"] in validation_titles)
    passages, gold_passage_by_question = build_passage_pool(validation)
    return answerable_questions(validation), passages, gold_passage_by_question

def main() -> None:
    questions, passages, gold = load_validation_benchmark()
    print(f"{len(questions)} answerable validation questions, {len(passages)} passages\n")

    all_results = {}
    for setting, run in [("document", run_document_level), ("collection", run_collection_level)]:
        all_results[setting] = {}
        for name, make_retriever in RETRIEVERS.items():
            all_results[setting][name] = run(make_retriever, questions, passages, gold)
            print(f"done: {setting:<10} {name}")
        table = pd.DataFrame(all_results[setting]).T[SHOWN_COLUMNS]
        print(f"\n=== {setting.upper()} LEVEL ===\n{table.round(3).to_string()}\n")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Saved {RESULTS_PATH}")

if __name__ == "__main__":
    main()