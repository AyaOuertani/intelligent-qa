"""M7.3 / Experiment D: evaluate extractive readers on SQuAD 2.0 (gold passage given).

Run from the repository root:
    python experiments/m7_3_evaluate_reader.py --readers models/reader_20k/final deepset/roberta-base-squad2

Protocol:
  1. VALIDATION subset -> tune each reader's no-answer threshold (balanced F1).
  2. TEST subset (official dev, never used before) -> final EM / F1 with that threshold.
The gold paragraph is given to the reader ("oracle retrieval"): this isolates READING
quality from retrieval quality (the full pipeline is evaluated in M8).
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from qa.data import is_answerable, load_split_definition, load_squad_v2
from qa.evaluation.qa_metrics import evaluate_answers, gold_answers_of, score_prediction
from qa.reader.inference import ExtractiveReader, tune_no_answer_threshold

RESULTS_PATH = Path("experiments/results/m7_3_reader_evaluation.json")
THRESHOLDS_PATH = Path("configs/reader_thresholds.json")
SEED = 42
CHUNK = 64  # (question, context) pairs sent to the reader at once


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readers", nargs="+", required=True, help="local model folders or Hugging Face names")
    parser.add_argument("--n", type=int, default=2000, help="questions per subset (validation and test)")
    return parser.parse_args()


def load_subsets(n: int):
    squad = load_squad_v2()
    validation_titles = set(load_split_definition("configs/squad_v2_article_splits.json")["validation_titles"])
    validation = squad["train"].filter(lambda ex: ex["title"] in validation_titles)
    test = squad["validation"]  # official dev set = our test set
    pick = lambda split: list(split.shuffle(seed=SEED).select(range(min(n, len(split)))))
    return pick(validation), pick(test)


def read_all(reader: ExtractiveReader, examples: list[dict]) -> tuple[list[dict], float]:
    """Reader output for every example + milliseconds per question."""
    start = time.perf_counter()
    outputs = []
    for first in range(0, len(examples), CHUNK):
        chunk = examples[first : first + CHUNK]
        outputs += reader.read([ex["question"] for ex in chunk], [ex["context"] for ex in chunk])
    return outputs, 1000 * (time.perf_counter() - start) / len(examples)


def main() -> None:
    args = parse_arguments()
    validation, test = load_subsets(args.n)
    print(f"validation subset: {len(validation)} questions, test subset: {len(test)} questions")

    thresholds = json.loads(THRESHOLDS_PATH.read_text()) if THRESHOLDS_PATH.exists() else {}
    all_results = {}
    for reader_name in args.readers:
        print(f"\n=== {reader_name} ===")
        reader = ExtractiveReader(reader_name)

        # 1. tune the threshold on validation
        outputs, _ = read_all(reader, validation)
        tuned = tune_no_answer_threshold(
            score_diffs=[o["score_diff"] for o in outputs],
            f1_if_answering=[score_prediction(o["answer"], gold_answers_of(ex))[1] for o, ex in zip(outputs, validation)],
            has_answer=[is_answerable(ex) for ex in validation],
        )
        thresholds[reader_name] = tuned["threshold"]
        print(f"tuned threshold: {tuned['threshold']:.3f} (validation balanced F1 {tuned['balanced_f1']:.1f})")

        # 2. evaluate on test: with threshold 0 (model's own choice) and with the tuned threshold
        outputs, ms_per_question = read_all(reader, test)
        for label, threshold in [("threshold 0", 0.0), ("tuned threshold", tuned["threshold"])]:
            predictions = {
                ex["id"]: (o["answer"] if o["score_diff"] > threshold else "") for o, ex in zip(outputs, test)
            }
            result = evaluate_answers(test, predictions)
            result["ms_per_question"] = ms_per_question
            all_results[f"{reader_name} | {label}"] = result

        examples_shown = [(ex["question"], gold_answers_of(ex)[0], o["answer"], round(o["score_diff"], 2))
                          for ex, o in list(zip(test, outputs))[:5]]
        print(pd.DataFrame(examples_shown, columns=["question", "gold", "predicted span", "score_diff"]).to_string())

    columns = ["exact", "f1", "HasAns_f1", "NoAns_f1", "balanced_f1", "ms_per_question"]
    print("\n=== TEST SUBSET (official dev, gold passage given) ===")
    print(pd.DataFrame(all_results).T[columns].round(1).to_string())

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"n": args.n, "results": all_results}, indent=2), encoding="utf-8")
    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULTS_PATH} and {THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()
