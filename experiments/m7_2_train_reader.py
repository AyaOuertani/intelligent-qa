#M7.2: fine-tune DistilBERT as an extractive reader on our SQuAD 2.0 TRAIN split.

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

from qa.data import load_split_definition, load_squad_v2
from qa.reader.features import prepare_training_features

SEED = 42


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", required=True, help="checkpoints + final model (use Google Drive in Colab)")
    parser.add_argument("--model_name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--max_examples", type=int, default=None, help="use only the first N examples per split")
    return parser.parse_args()


def load_train_and_validation(max_examples: int | None):
    squad = load_squad_v2()
    validation_titles = set(load_split_definition("configs/squad_v2_article_splits.json")["validation_titles"])
    train = squad["train"].filter(lambda ex: ex["title"] not in validation_titles)
    validation = squad["train"].filter(lambda ex: ex["title"] in validation_titles)
    if max_examples:
        train = train.shuffle(seed=SEED).select(range(min(max_examples, len(train))))
        validation = validation.shuffle(seed=SEED).select(range(min(max_examples // 5, len(validation))))
    return train, validation


def main() -> None:
    args = parse_arguments()
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (training on CPU will be very slow)")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    # The pretrained DistilBERT body + a NEW, randomly initialised QA head (2 outputs per token:
    # start logit, end logit). The warning about "newly initialized weights" is expected.
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)

    train, validation = load_train_and_validation(args.max_examples)

    def to_features(examples):
                return prepare_training_features(examples, tokenizer, pad_to_max_length=False)

    train_features = train.map(to_features, batched=True, remove_columns=train.column_names)
    validation_features = validation.map(to_features, batched=True, remove_columns=validation.column_names)
    print(f"train: {len(train)} examples -> {len(train_features)} features")
    print(f"validation: {len(validation)} examples -> {len(validation_features)} features")

    steps_per_epoch = math.ceil(len(train_features) / args.batch_size)
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    training_arguments = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=16,
        learning_rate=args.learning_rate,  # small: we adjust pretrained weights, not learn from scratch
        weight_decay=0.01,  # mild regularisation
        warmup_steps=int(0.1 * total_steps),  # learning rate rises during the first 10% of steps...
        lr_scheduler_type="linear",  # ...then decreases linearly to 0
        fp16=torch.cuda.is_available(),  # 16-bit numbers on GPU: less memory, faster
        eval_strategy="steps",
        eval_steps=max(1, steps_per_epoch // 2),  # validation loss twice per epoch
        save_strategy="steps",
        save_steps=max(1, steps_per_epoch // 2),  # checkpoint at the same moments
        save_total_limit=2,  # keep only the 2 latest checkpoints on Drive
        logging_steps=100,
        seed=SEED,
        train_sampling_strategy="group_by_length",  # batch windows of similar length: even less padding
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_features,
        eval_dataset=validation_features,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    has_checkpoint = any(Path(args.output_dir).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if has_checkpoint else None)

    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    history = [
        entry for entry in trainer.state.log_history
        if "loss" in entry or "eval_loss" in entry or "train_runtime" in entry
    ]
    (final_dir / "training_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved the trained reader to {final_dir}")


if __name__ == "__main__":
    main()