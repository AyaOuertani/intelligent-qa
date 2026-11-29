#M6 / Experiment C: semantic retrieval vs BM25, on VALIDATION.
import json
from pathlib import Path

import pandas as pd

from qa.evaluation.retrieval_benchmark import run_collection_level, run_document_level
from qa.preprocessing import LexicalPreprocessingConfig as Prep
from qa.retrieval.bm25 import Bm25Retriever
from qa.retrieval.dense import SentenceEmbeddingRetriever
from qa.retrieval.glove import AveragedWordVectorRetriever, load_glove
from qa.retrieval.hybrid import ReciprocalRankFusionRetriever

from m4_tfidf_retrieval import load_validation_benchmark  # same questions and pools as M4 and M5

RESULTS_PATH = Path("experiments/results/m6_semantic_validation.json")
SHOWN_COLUMNS = ["recall@1", "recall@5", "recall@10", "mrr", "index_seconds", "ms_per_question"]
SETTINGS = {"document": run_document_level, "collection": run_collection_level}
CLEAN_MODEL = "sentence-transformers/msmarco-MiniLM-L6-cos-v5"


def main() -> None:
    import torch

    print("GPU available:", torch.cuda.is_available())
    benchmark = load_validation_benchmark()
    print(f"{len(benchmark[0])} answerable validation questions, {len(benchmark[1])} passages")
    glove = load_glove()

    runs = {
        "B1 BM25 (M5 choice)": lambda: Bm25Retriever(Prep(stem=True)),
        "C1 GloVe average": lambda: AveragedWordVectorRetriever(glove),
        "C2a SBERT msmarco": lambda: SentenceEmbeddingRetriever(CLEAN_MODEL),
        "C2b SBERT all-MiniLM (saw SQuAD)": lambda: SentenceEmbeddingRetriever(
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        "C2c SBERT multi-qa (saw SQuAD)": lambda: SentenceEmbeddingRetriever(
            "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
        ),
        "C3 hybrid BM25 + C2a (RRF)": lambda: ReciprocalRankFusionRetriever(
            [Bm25Retriever(Prep(stem=True)), SentenceEmbeddingRetriever(CLEAN_MODEL)]
        ),
    }

    results = {setting: {} for setting in SETTINGS}
    for name, make_retriever in runs.items():
        for setting, run in SETTINGS.items():
            results[setting][name] = run(make_retriever, *benchmark)
        print(f"done: {name}")

    for setting in SETTINGS:
        table = pd.DataFrame(results[setting]).T[SHOWN_COLUMNS]
        print(f"\n=== {setting.upper()} LEVEL ===\n{table.round(3).to_string()}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULTS_PATH}")


if __name__ == "__main__":
    main()