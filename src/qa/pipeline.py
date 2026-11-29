"""The full question answering system (Milestone M8).

    document passages --BM25--> top-K passages --reader--> best span --threshold--> answer or "no reliable answer"

BM25 was chosen in M5/M6 (best and fastest retriever); the reader and its threshold in M7.3.
"""

from __future__ import annotations

import numpy as np

from qa.preprocessing import LexicalPreprocessingConfig
from qa.retrieval.bm25 import Bm25Retriever


def combine_reader_outputs(outputs: list[dict]) -> dict:
    """Answer over several passages: the best span anywhere; the no-answer score is the
    lowest over passages (if one passage clearly contains the answer, other passages
    without it must not veto it). Returns the index of the winning passage too."""
    best = int(np.argmax([o["span_score"] for o in outputs]))
    null_score = min(o["null_score"] for o in outputs)
    return {**outputs[best], "passage_rank": best, "score_diff": outputs[best]["span_score"] - null_score}


class QuestionAnsweringPipeline:
    def __init__(self, reader, threshold: float = 0.0, top_k: int = 3, make_retriever=None):
        """
        reader:    an ExtractiveReader (or anything with .read(questions, contexts)).
        threshold: answer only if score_diff > threshold (tuned on validation, M7.3).
        top_k:     passages given to the reader (chosen in M8).
        """
        self.reader = reader
        self.threshold = threshold
        self.top_k = top_k
        self.make_retriever = make_retriever or (lambda: Bm25Retriever(LexicalPreprocessingConfig(stem=True)))

    def index(self, passages: list[dict]) -> None:
        """passages: [{"passage_id", "context", ...optional "page"}] from one document."""
        self.passages = {p["passage_id"]: p for p in passages}
        self.retriever = self.make_retriever()
        self.retriever.index(passages)

    def ask(self, question: str) -> dict:
        hits = self.retriever.search(question, k=self.top_k)
        contexts = [self.passages[passage_id]["context"] for passage_id, _ in hits]
        best = combine_reader_outputs(self.reader.read([question] * len(contexts), contexts))
        passage = self.passages[hits[best["passage_rank"]][0]]
        return {
            "question": question,
            "is_answer": bool(best["answer"]) and best["score_diff"] > self.threshold,
            "answer": best["answer"],
            "confidence": best["score_diff"],
            "threshold": self.threshold,
            "passage": passage,
            "start_char": best["start_char"],
            "end_char": best["end_char"],
            "retrieved": hits,
        }
