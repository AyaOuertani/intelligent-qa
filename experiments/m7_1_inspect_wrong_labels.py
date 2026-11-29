"""M7.1: look at the training labels that do not decode to the exact gold answer."""

from m7_1_check_features import check_labels  # noqa: F401  (also loads the tokenizer)
from m7_1_check_features import tokenizer
from qa.data import load_split_definition, load_squad_v2
from qa.reader.features import (
    CLS_INDEX, DOC_STRIDE, MAX_LENGTH,
    answer_text_from_positions, prepare_training_features, tokenize_question_and_context,
)


def find_wrong_labels(examples: dict) -> dict:
    features = prepare_training_features(examples, tokenizer)
    encoding = tokenize_question_and_context(examples, tokenizer, MAX_LENGTH, DOC_STRIDE)
    rows = {"gold": [], "decoded": [], "kind": []}
    for i, (start, end) in enumerate(zip(features["start_positions"], features["end_positions"])):
        example = encoding["overflow_to_sample_mapping"][i]
        if start == CLS_INDEX and end == CLS_INDEX:
            continue
        gold = examples["answers"][example]["text"][0]
        decoded = answer_text_from_positions(examples["context"][example], encoding["offset_mapping"][i], start, end)
        if decoded == gold:
            continue
        if decoded == gold.strip():
            kind = "spaces only"
        elif gold.strip() in decoded:
            kind = "label slightly longer (answer cut inside a token)"
        else:
            kind = "OTHER - look closely"
        rows["gold"].append(gold)
        rows["decoded"].append(decoded)
        rows["kind"].append(kind)
    return rows


squad = load_squad_v2()
validation_titles = set(load_split_definition("configs/squad_v2_article_splits.json")["validation_titles"])
train = squad["train"].filter(lambda ex: ex["title"] not in validation_titles)
wrong = train.map(find_wrong_labels, batched=True, remove_columns=train.column_names).to_pandas()

print(wrong["kind"].value_counts().to_string(), "\n")
for kind, group in wrong.groupby("kind"):
    print(f"--- {kind} (first 8) ---")
    for _, row in group.head(8).iterrows():
        print(f"gold: {row['gold']!r:40} decoded: {row['decoded']!r}")