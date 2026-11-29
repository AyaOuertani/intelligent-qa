#Answer metrics: did we extract the right words?

from __future__ import annotations

import re 
import string
from collections import Counter

ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = set(string.punctuation)

#Official Official SQuAD normalisation:
#lowercase -> remove punctuation -> remove a/an/the -> collapse spaces.
def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(char for char in text if char not in PUNCTUATION)
    text = ARTICLES.sub(" ", text)
    return " ".join(text.split())

#1.0 if both are identical after normalisation
def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))

#Word-overlap F1 between prediction and gold
def token_f1(prediction: str, gold: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not prediction_tokens or not gold_tokens:
        return float(prediction_tokens == gold_tokens)
    shared = Counter(prediction_tokens) & Counter(gold_tokens)
    n_shared = sum(shared.values())
    if n_shared == 0:
        return 0.0
    precision = n_shared / len(prediction_tokens)
    recall = n_shared / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

#Gold answer texts; [""] for an unanswerable question.
def gold_answers_of(example: dict) -> list[str]:
    answers = [a for a in example["answers"]["text"] if normalize_answer(a)]
    return answers or [""]

#(EM, F1) against the best-matching gold answer.
def score_prediction(prediction: str, gold_answers: list[str]) -> tuple[float, float]:
    return(
        max(exact_match(prediction, gold) for gold in gold_answers),
        max(token_f1(prediction, gold) for gold in gold_answers),
    )
    
#EM and F1 overall, for answerable (HasAns) and unanswerable (NoAns) questions.
def evaluate_answers(examples, predictions: dict[str, str]) -> dict[str, float]:
    scores = {"HasAns": [], "NoAns":[]}
    for example in examples:
        if example["id"] not in predictions:
            raise KeyError(f"no prediction for question {example['id']}")
        gold_answers = gold_answers_of(example)
        group = "NoAns" if gold_answers == [""] else "HasAns"
        scores[group].append(score_prediction(predictions[example["id"]], gold_answers))
        
    def mean_percent(values: list[float]) -> float:
        return 100 * sum(values) / len(values) if values else 0.0

    all_scores = scores["HasAns"] + scores["NoAns"]
    results = {
        "total": len(all_scores),
        "exact": mean_percent([em for em, _ in all_scores]),
        "f1": mean_percent([f1 for _, f1 in all_scores]),
    }
    for group, group_scores in scores.items():
        results[f"{group}_total"] = len(group_scores)
        results[f"{group}_exact"] = mean_percent([em for em, _ in group_scores])
        results[f"{group}_f1"] = mean_percent([f1 for _, f1 in group_scores])
    results["balanced_f1"] = (results["HasAns_f1"] + results["NoAns_f1"]) / 2
    return results   