"""Reading answers out of a fine-tuned QA model (Milestone M7.3).

For every window the model outputs, per token, a START score and an END score.
  - best span   = the (start, end) pair with the highest start + end score, where
                  both tokens are in the context, start <= end, and the span is short;
  - null score  = start score of [CLS] + end score of [CLS]  ("no answer" option).
score_diff = best span score - null score. The reader answers only if
score_diff > threshold; the threshold is tuned on validation data (M7.3).
"""

from __future__ import annotations

import numpy as np

from qa.reader.features import DOC_STRIDE, MAX_LENGTH


def best_span_in_window(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    context_tokens: list[int],
    max_answer_tokens: int = 30,
    n_best: int = 20,
) -> tuple[float, int, int]:
    """(score, start token, end token) of the best valid span in one window; (-inf, -1, -1) if none.

    Only the n_best highest start and end scores are combined: 20 x 20 = 400 pairs
    instead of every possible pair, with the same result in practice.
    """
    context = np.array(context_tokens)
    top_starts = context[np.argsort(-start_logits[context])[:n_best]]
    top_ends = context[np.argsort(-end_logits[context])[:n_best]]
    best = (-np.inf, -1, -1)
    for start in top_starts:
        for end in top_ends:
            if end < start or end - start + 1 > max_answer_tokens:
                continue
            score = float(start_logits[start] + end_logits[end])
            if score > best[0]:
                best = (score, int(start), int(end))
    return best


class ExtractiveReader:
    """A fine-tuned extractive QA model (ours in models/reader_20k/final, or a Hugging Face name)."""

    def __init__(self, model_name_or_path: str, batch_size: int = 16, max_answer_tokens: int = 30):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name_or_path).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()  # 16-bit inference: about 2x faster, same answers in practice
        self.name = model_name_or_path
        self.batch_size = batch_size
        self.max_answer_tokens = max_answer_tokens

    def read(self, questions: list[str], contexts: list[str]) -> list[dict]:
        """Best answer for each (question, context) pair.

        Returns per pair: answer (text), start_char, end_char, span_score, null_score, score_diff.
        A long context is split into windows; its best span is the best over all windows,
        its null score the LOWEST over windows (one window clearly without the answer
        must not hide another window that has it).
        """
        encoding = self.tokenizer(
            [q.strip() for q in questions],
            contexts,
            truncation="only_second",
            max_length=MAX_LENGTH,
            stride=DOC_STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        pair_of_window = encoding["overflow_to_sample_mapping"].tolist()
        offsets = encoding["offset_mapping"].tolist()
        model_inputs = {k: encoding[k] for k in ("input_ids", "attention_mask") if k in encoding}

        start_logits, end_logits = [], []
        with self.torch.no_grad():  # inference only: no gradients, less memory
            for first in range(0, len(pair_of_window), self.batch_size):
                batch = {k: v[first : first + self.batch_size].to(self.device) for k, v in model_inputs.items()}
                output = self.model(**batch)
                start_logits.append(output.start_logits.float().cpu().numpy())
                end_logits.append(output.end_logits.float().cpu().numpy())
        start_logits = np.concatenate(start_logits)
        end_logits = np.concatenate(end_logits)

        results = [
            {"answer": "", "start_char": None, "end_char": None, "span_score": -np.inf, "null_score": np.inf}
            for _ in questions
        ]
        for window, pair in enumerate(pair_of_window):
            result = results[pair]
            result["null_score"] = min(result["null_score"], float(start_logits[window][0] + end_logits[window][0]))
            sequence_ids = encoding.sequence_ids(window)
            context_tokens = [i for i, s in enumerate(sequence_ids) if s == 1]
            score, start, end = best_span_in_window(
                start_logits[window], end_logits[window], context_tokens, self.max_answer_tokens
            )
            if score > result["span_score"]:
                start_char, end_char = offsets[window][start][0], offsets[window][end][1]
                result.update(
                    span_score=score,
                    start_char=start_char,
                    end_char=end_char,
                    answer=contexts[pair][start_char:end_char],
                )
        for result in results:
            result["score_diff"] = result["span_score"] - result["null_score"]
        return results


def tune_no_answer_threshold(score_diffs, f1_if_answering, has_answer) -> dict:
    """Threshold that maximises balanced F1 = mean(HasAns F1, NoAns F1) on validation.

    For each question we know its F1 if the reader answers (f1_if_answering) and if it
    abstains (1 for an unanswerable question, 0 otherwise). Trying every observed
    score_diff as the threshold covers every possible decision.
    """
    diffs = np.asarray(score_diffs, dtype=float)
    f1_answer = np.asarray(f1_if_answering, dtype=float)
    has_answer = np.asarray(has_answer, dtype=bool)
    f1_abstain = (~has_answer).astype(float)

    best_threshold, best_balanced = 0.0, -1.0
    for threshold in np.concatenate([[-np.inf], np.unique(diffs)]):
        answers = diffs > threshold
        f1 = np.where(answers, f1_answer, f1_abstain)
        balanced = (f1[has_answer].mean() + f1[~has_answer].mean()) / 2
        if balanced > best_balanced:
            best_threshold, best_balanced = float(threshold), float(balanced)
    return {"threshold": best_threshold, "balanced_f1": 100 * best_balanced}
