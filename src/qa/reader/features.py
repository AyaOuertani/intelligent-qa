#Turning SQuAD examples into DistilBERT inputs .
from __future__ import annotations

MAX_LENGTH = 384  # question + context tokens per window (standard for SQuAD)
DOC_STRIDE = 128  # overlap between consecutive windows of the same context
CLS_INDEX = 0  # position of [CLS]: the "no answer" target


def tokenize_question_and_context(examples: dict, tokenizer, max_length: int, doc_stride: int, pad_to_max_length: bool = True):
    #Tokenise question/context pairs; long contexts become several windows
    questions = [q.strip() for q in examples["question"]]
    return tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length" if pad_to_max_length else False,
    )


#First and last token index belonging to the context in one window.
def context_token_range(encoding, feature_index: int) -> tuple[int, int]:
    sequence_ids = encoding.sequence_ids(feature_index)
    first = sequence_ids.index(1)
    last = len(sequence_ids) - 1 - sequence_ids[::-1].index(1)
    return first, last


#Token indices of the answer span, or (CLS, CLS) if the answer is not fully in this window
def answer_token_positions(offsets, first: int, last: int, start_char: int, end_char: int) -> tuple[int, int]:
    if offsets[first][0] > start_char or offsets[last][1] < end_char:
        return CLS_INDEX, CLS_INDEX  # the answer is (partly) outside this window
    start_token = first
    while start_token <= last and offsets[start_token][0] <= start_char:
        start_token += 1
    end_token = last
    while end_token >= first and offsets[end_token][1] >= end_char:
        end_token -= 1
    return start_token - 1, end_token + 1  # each loop overshoots by one token


#Batched function for datasets.map(): adds start_positions / end_positions labels
def prepare_training_features(examples: dict, tokenizer, max_length: int = MAX_LENGTH, doc_stride: int = DOC_STRIDE, pad_to_max_length: bool = True,):
    encoding = tokenize_question_and_context(examples, tokenizer, max_length, doc_stride, pad_to_max_length)
    example_of_feature = encoding.pop("overflow_to_sample_mapping")  # window -> its source example
    offset_mapping = encoding.pop("offset_mapping")

    start_positions, end_positions = [], []
    for feature_index, offsets in enumerate(offset_mapping):
        answers = examples["answers"][example_of_feature[feature_index]]
        if not answers["answer_start"]:  # unanswerable question
            start_positions.append(CLS_INDEX)
            end_positions.append(CLS_INDEX)
            continue
        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])
        first, last = context_token_range(encoding, feature_index)
        start, end = answer_token_positions(offsets, first, last, start_char, end_char)
        start_positions.append(start)
        end_positions.append(end)

    encoding["start_positions"] = start_positions
    encoding["end_positions"] = end_positions
    return encoding


def answer_text_from_positions(context: str, offsets, start: int, end: int) -> str:
    """Map token positions back to the exact substring of the original context ("" for CLS)."""
    if start == CLS_INDEX and end == CLS_INDEX:
        return ""
    return context[offsets[start][0] : offsets[end][1]]