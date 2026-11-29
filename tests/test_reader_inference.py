"""Tests for M7.3: choosing the best span and the no-answer threshold."""

import numpy as np
import pytest

from qa.reader.inference import best_span_in_window, tune_no_answer_threshold


def test_best_span_is_highest_start_plus_end_inside_context():
    # tokens 0 = [CLS], 1-2 = question, 3-6 = context
    start = np.array([9.0, 8.0, 0.0, 1.0, 5.0, 0.0, 0.0])
    end = np.array([9.0, 0.0, 8.0, 0.0, 0.0, 4.0, 1.0])
    score, s, e = best_span_in_window(start, end, context_tokens=[3, 4, 5, 6])
    assert (s, e) == (4, 5) and score == pytest.approx(9.0)  # 5 + 4; [CLS] and question are ignored


def test_end_before_start_and_too_long_spans_are_rejected():
    start = np.array([0.0, 0.0, 1.0, 9.0])
    end = np.array([0.0, 8.0, 0.0, 0.0])  # best end (token 1) is BEFORE best start (token 3)
    score, s, e = best_span_in_window(start, end, context_tokens=[1, 2, 3])
    assert s <= e
    _, s, e = best_span_in_window(np.array([0, 9.0, 0, 0]), np.array([0, 0, 0, 9.0]), [1, 2, 3], max_answer_tokens=2)
    assert e - s + 1 <= 2


def test_threshold_maximises_balanced_f1():
    # two answerable questions (answering gives F1 1.0) with high score_diff,
    # two unanswerable ones (answering gives F1 0.0) with low score_diff
    tuned = tune_no_answer_threshold(
        score_diffs=[5.0, 3.0, -1.0, 0.5],
        f1_if_answering=[1.0, 1.0, 0.0, 0.0],
        has_answer=[True, True, False, False],
    )
    # any threshold in [0.5, 3.0) separates them perfectly: balanced F1 = 100
    assert tuned["balanced_f1"] == pytest.approx(100.0)
    assert 0.5 <= tuned["threshold"] < 3.0
