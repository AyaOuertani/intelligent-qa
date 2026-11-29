#Tests for M7.1: from character answers to token positions, and back

import pytest

from qa.reader.features import (
    CLS_INDEX,
    answer_text_from_positions,
    answer_token_positions,
    prepare_training_features,
)

AI_CONTEXT = "Artificial intelligence was founded as an academic discipline in 1956."


def test_answer_token_positions_with_hand_made_offsets():
    # context tokens: "founded"(0-7) "in"(8-10) "1956"(11-15); [CLS] at 0, context tokens at 3..5
    offsets = [(0, 0), (0, 4), (0, 0), (0, 7), (8, 10), (11, 15), (0, 0)]
    assert answer_token_positions(offsets, 3, 5, start_char=11, end_char=15) == (5, 5)  # "1956"
    assert answer_token_positions(offsets, 3, 5, start_char=8, end_char=15) == (4, 5)  # "in 1956"


def test_answer_outside_window_points_to_cls():
    offsets = [(0, 0), (0, 4), (0, 0), (0, 7), (8, 10), (0, 0)]  # window ends at char 10
    assert answer_token_positions(offsets, 3, 4, start_char=11, end_char=15) == (CLS_INDEX, CLS_INDEX)


# ---- with the real DistilBERT tokenizer (downloaded once, about 0.5 MB) ----

@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("distilbert-base-uncased")
    except OSError:
        pytest.skip("tokenizer not downloadable (no internet)")


def batch(question, context, answer_text=None):
    start = [context.index(answer_text)] if answer_text else []
    return {
        "question": [question],
        "context": [context],
        "answers": [{"text": [answer_text] if answer_text else [], "answer_start": start}],
    }


def test_labels_decode_back_to_the_gold_answer(tokenizer):
    features = prepare_training_features(batch("When was AI founded?", AI_CONTEXT, "1956"), tokenizer)
    assert len(features["input_ids"]) == 1  # short context: one window
    encoding = tokenizer(
        "When was AI founded?", AI_CONTEXT, return_offsets_mapping=True, max_length=384, truncation="only_second"
    )
    start, end = features["start_positions"][0], features["end_positions"][0]
    assert answer_text_from_positions(AI_CONTEXT, encoding["offset_mapping"], start, end) == "1956"


def test_unanswerable_question_points_to_cls(tokenizer):
    features = prepare_training_features(batch("Who funded AI?", AI_CONTEXT), tokenizer)
    assert features["start_positions"] == [CLS_INDEX] and features["end_positions"] == [CLS_INDEX]


def test_long_context_is_split_into_overlapping_windows(tokenizer):
    filler = "Nothing important happens in this sentence. " * 40
    context = filler + AI_CONTEXT  # the answer is at the very end
    features = prepare_training_features(
        batch("When was AI founded?", context, "1956"), tokenizer, max_length=64, doc_stride=16
    )
    n_windows = len(features["input_ids"])
    assert n_windows > 1
    assert all(len(ids) == 64 for ids in features["input_ids"])  # padded to max_length
    # only the last window contains "1956"; the others are labelled "no answer here"
    assert features["start_positions"][:-1] == [CLS_INDEX] * (n_windows - 1)
    assert features["start_positions"][-1] != CLS_INDEX