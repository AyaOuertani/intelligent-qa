"""M2 demo: what preprocessing and segmentation do to real SQuAD text.

Run from the repository root:
    python experiments/m2_preprocessing_demo.py
"""

from statistics import mean, median

from qa.data import load_squad_v2
from qa.preprocessing import LexicalPreprocessingConfig, preprocess_for_lexical_retrieval
from qa.segmentation import count_words, segment_document

CONFIGS = {
    "lowercase only": LexicalPreprocessingConfig(fold_accents=False, remove_stopwords=False),
    "+ accent folding": LexicalPreprocessingConfig(remove_stopwords=False),
    "+ stopword removal": LexicalPreprocessingConfig(),
    "+ Porter stemming": LexicalPreprocessingConfig(stem=True),
}


def show_preprocessing(question: str, context: str) -> None:
    print(f"Question: {question}\n")
    for name, config in CONFIGS.items():
        question_tokens = preprocess_for_lexical_retrieval(question, config)
        context_tokens = set(preprocess_for_lexical_retrieval(context, config))
        shared = [t for t in question_tokens if t in context_tokens]
        print(f"{name:>20}: {question_tokens}")
        print(f"{'shared with context':>20}: {shared}\n")


def compare_segmentation_with_squad_paragraphs(article_rows) -> None:
    """Glue one article's paragraphs into one text, re-segment it, compare sizes."""
    paragraphs = list(dict.fromkeys(row["context"] for row in article_rows))  # unique, in order
    passages = segment_document("\n\n".join(paragraphs))
    paragraph_sizes = [count_words(p) for p in paragraphs]
    passage_sizes = [p["word_count"] for p in passages]
    print(f"Article: {article_rows[0]['title']}")
    print(f"  original paragraphs : {len(paragraph_sizes)}, median {median(paragraph_sizes)} words, mean {mean(paragraph_sizes):.0f}")
    print(f"  our passages        : {len(passage_sizes)}, median {median(passage_sizes)} words, mean {mean(passage_sizes):.0f}")
    print(f"\nFirst passage:\n{passages[0]['text']}\n")
    print(f"Second passage (starts with the last sentence of the first):\n{passages[1]['text']}")


def main() -> None:
    squad = load_squad_v2()
    first = squad["train"][0]  # "When did Beyonce start becoming popular?"
    show_preprocessing(first["question"], first["context"])
    article = squad["train"].filter(lambda ex: ex["title"] == first["title"])
    compare_segmentation_with_squad_paragraphs(article)


if __name__ == "__main__":
    main()
