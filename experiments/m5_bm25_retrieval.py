#M5 / Experiment B: BM25 vs the best TF-IDF (A7), on VALIDATION.

import json
from itertools import product
from pathlib import Path

import pandas as pd

from qa.evaluation.retrieval_benchmark import run_collection_level, run_document_level
from qa.preprocessing import LexicalPreprocessingConfig as Prep
from qa.retrieval.bm25 import Bm25Retriever
from qa.retrieval.tfidf import TfidfRetriever

from m4_tfidf_retrieval import load_validation_benchmark  # same questions and pools as M4

RESULTS_PATH = Path("experiments/results/m5_bm25_validation.json")
K1_VALUES = (0.9, 1.2, 1.5, 2.0)
B_VALUES = (0.5, 0.75, 0.9)
SHOWN_COLUMNS = ["recall@1", "recall@5", "recall@10", "mrr", "ms_per_question"]
SETTINGS = {"document": run_document_level, "collection": run_collection_level}


def run_both_settings(make_retriever, benchmark) -> dict:
    return {setting: run(make_retriever, *benchmark) for setting, run in SETTINGS.items()}


def print_table(title: str, results: dict, setting: str) -> None:
    table = pd.DataFrame({name: r[setting] for name, r in results.items()}).T[SHOWN_COLUMNS]
    print(f"\n=== {title}: {setting.upper()} LEVEL ===\n{table.round(3).to_string()}")


def main() -> None:
    benchmark = load_validation_benchmark()
    print(f"{len(benchmark[0])} answerable validation questions, {len(benchmark[1])} passages")

    # Step 1: standard parameters
    main_runs = {
        "A7 TF-IDF (M4 best)": lambda: TfidfRetriever(Prep(stem=True), use_bigrams=True, sublinear_tf=True),
        "B1 BM25 k1=1.2 b=0.75": lambda: Bm25Retriever(Prep(stem=True)),
        "B2 B1 + bigrams": lambda: Bm25Retriever(Prep(stem=True), use_bigrams=True),
    }
    main_results = {name: run_both_settings(make, benchmark) for name, make in main_runs.items()}
    for setting in SETTINGS:
        print_table("STANDARD PARAMETERS", main_results, setting)

    # Step 2: grid search on the better of B1 / B2
    use_bigrams = main_results["B2 B1 + bigrams"]["document"]["mrr"] > main_results["B1 BM25 k1=1.2 b=0.75"]["document"]["mrr"]
    print(f"\nGrid search with bigrams={use_bigrams} ({len(K1_VALUES) * len(B_VALUES)} combinations)...")
    grid_results = {
        f"k1={k1} b={b}": run_both_settings(
            lambda k1=k1, b=b: Bm25Retriever(Prep(stem=True), use_bigrams=use_bigrams, k1=k1, b=b), benchmark
        )
        for k1, b in product(K1_VALUES, B_VALUES)
    }
    for setting in SETTINGS:
        print_table("GRID SEARCH", grid_results, setting)
    best = max(grid_results, key=lambda name: grid_results[name]["document"]["mrr"])
    print(f"\nBest by document-level MRR: {best} (bigrams={use_bigrams})")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"standard": main_results, "grid": grid_results, "grid_bigrams": use_bigrams, "best": best}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()