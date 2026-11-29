#M7.1: build DistilBERT training features for our SQuAD 2.0 TRAIN split and verify every label

import pandas as pd
from transformers import AutoTokenizer

from qa.data import load_split_definition, load_squad_v2
from qa.reader.features import (
    CLS_INDEX,
    DOC_STRIDE,
    MAX_LENGTH,
    answer_text_from_positions,
    prepare_training_features,
    tokenize_question_and_context,
)

MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def check_labels(examples: dict) -> dict:
    """One output row per window (feature): is it labelled 'no answer', and is the label correct?"""
    features = prepare_training_features(examples, tokenizer)
    encoding = tokenize_question_and_context(examples, tokenizer, MAX_LENGTH, DOC_STRIDE)  # again, to keep offsets
    rows = {"example_id": [], "answerable": [], "labelled_no_answer": [], "label_correct": []}
    for i, (start, end) in enumerate(zip(features["start_positions"], features["end_positions"])):
        example = encoding["overflow_to_sample_mapping"][i]
        answers = examples["answers"][example]
        no_answer_label = start == CLS_INDEX and end == CLS_INDEX
        decoded = answer_text_from_positions(examples["context"][example], encoding["offset_mapping"][i], start, end)
        rows["example_id"].append(examples["id"][example])
        rows["answerable"].append(bool(answers["text"]))
        rows["labelled_no_answer"].append(no_answer_label)
        rows["label_correct"].append(no_answer_label or decoded == answers["text"][0])
    return rows


def main() -> None:
    squad = load_squad_v2()
    validation_titles = set(load_split_definition("configs/squad_v2_article_splits.json")["validation_titles"])
    train = squad["train"].filter(lambda ex: ex["title"] not in validation_titles)

    checked = train.map(check_labels, batched=True, remove_columns=train.column_names).to_pandas()
    windows_per_example = checked.groupby("example_id").size()
    answerable = checked[checked["answerable"]]

    report = {
        "training examples": len(train),
        "training features (windows)": len(checked),
        "examples split into 2+ windows": int((windows_per_example > 1).sum()),
        "windows labelled 'no answer'": int(checked["labelled_no_answer"].sum()),
        "  of which from answerable questions (answer outside the window)": int(answerable["labelled_no_answer"].sum()),
        "WRONG LABELS (must be 0)": int((~checked["label_correct"]).sum()),
    }
    print(pd.Series(report).to_string())


if __name__ == "__main__":
    main()