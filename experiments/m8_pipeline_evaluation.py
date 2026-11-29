"""M8 / Experiment E: the full pipeline (BM25 -> reader -> threshold) on the TEST subset.

Run from the repository root (after M7.3, which saves the thresholds):
    python experiments/m8_pipeline_evaluation.py --reader deepset/roberta-base-squad2

Setting = one uploaded document: for each question, BM25 searches the paragraphs of its
own Wikipedia article (document level, M4-M6). The reader reads the top K passages.
We read the top 5 once and derive K = 1, 3, 5 from it (each passage is read independently).
Error attribution: a wrong answer whose gold passage was NOT retrieved is a retrieval error,
otherwise a reading error.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from qa.data import build_passage_pool, load_squad_v2
from qa.evaluation.qa_metrics import evaluate_answers, gold_answers_of, score_prediction
from qa.pipeline import combine_reader_outputs
from qa.preprocessing import LexicalPreprocessingConfig
from qa.reader.inference import ExtractiveReader
from qa.retrieval.bm25 import Bm25Retriever

RESULTS_PATH = Path("experiments/results/m8_pipeline_test.json")
THRESHOLDS_PATH = Path("configs/reader_thresholds.json")
K_VALUES = (1, 3, 5)
SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", required=True)
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    threshold = json.loads(THRESHOLDS_PATH.read_text())[args.reader]
    test = load_squad_v2()["validation"]  # official dev = our test set
    passages, gold_passage = build_passage_pool(test)
    passages_by_title = defaultdict(list)
    for passage in passages:
        passages_by_title[passage["title"]].append(passage)
    questions = list(test.shuffle(seed=SEED).select(range(min(args.n, len(test)))))
    reader = ExtractiveReader(args.reader)

    retrievers, rows = {}, []
    start = time.perf_counter()
    for question in questions:
        title = question["title"]
        if title not in retrievers:  # one index per article = one "uploaded document"
            retrievers[title] = Bm25Retriever(LexicalPreprocessingConfig(stem=True))
            retrievers[title].index(passages_by_title[title])
        hits = retrievers[title].search(question["question"], k=max(K_VALUES))
        context_of = {p["passage_id"]: p["context"] for p in passages_by_title[title]}
        outputs = reader.read([question["question"]] * len(hits), [context_of[pid] for pid, _ in hits])
        rows.append((question, [pid for pid, _ in hits], outputs))
    ms_per_question_k5 = 1000 * (time.perf_counter() - start) / len(questions)

    results, attribution = {}, {}
    for k in K_VALUES:
        predictions, retrieval_errors, reading_errors = {}, 0, 0
        for question, hit_ids, outputs in rows:
            best = combine_reader_outputs(outputs[:k])
            prediction = best["answer"] if best["score_diff"] > threshold else ""
            predictions[question["id"]] = prediction
            exact, _ = score_prediction(prediction, gold_answers_of(question))
            if question["answers"]["text"] and exact == 0:
                if gold_passage[question["id"]] in hit_ids[:k]:
                    reading_errors += 1
                else:
                    retrieval_errors += 1
        results[f"K={k}"] = evaluate_answers(questions, predictions)
        attribution[f"K={k}"] = {"retrieval errors": retrieval_errors, "reading errors": reading_errors}

    columns = ["exact", "f1", "HasAns_f1", "NoAns_f1", "balanced_f1"]
    print(f"\n=== PIPELINE on {len(questions)} test questions, reader {args.reader}, threshold {threshold:.2f} ===")
    print(pd.DataFrame(results).T[columns].round(1).to_string())
    print("\nWrong answers on ANSWERABLE questions, by cause:")
    print(pd.DataFrame(attribution).T.to_string())
    print(f"\nTime per question with K=5: {ms_per_question_k5:.0f} ms (reading time grows with K)")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({
        "reader": args.reader, "threshold": threshold, "n": len(questions),
        "results": results, "error_attribution": attribution, "ms_per_question_k5": ms_per_question_k5,
    }, indent=2), encoding="utf-8")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
